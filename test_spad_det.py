from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from spad_rtmdet.infer_utils import (
    apply_tracker,
    build_preprocessor,
    build_vis_frame,
    default_test_name_from_json,
    eval_dir,
    evaluate_predictions,
    frame_record_from_result,
    init_tracker,
    iter_raw_video_sources_from_sample_path,
    json_default,
    model_name_from_ckpt,
    prepare_raw_chunk_for_spad,
    resolve_device,
    result_from_detection,
    sample_specs_from_json,
    save_prediction_json,
    slice_raw_chunk,
    video_num_bins,
    vis_dir,
)
from spad_rtmdet.model import SpadRTMDetModel


def parse_args():
    ap = argparse.ArgumentParser(description="Run a trained SpadRTMDet checkpoint on a VisionSIM test split")
    ap.add_argument("--ckpt", type=str, required=True, help="Trained SpadRTMDet checkpoint")
    ap.add_argument("--test_json", type=str, required=True, help="VisionSIM test split JSON")
    ap.add_argument("--device", type=str, default="")
    ap.add_argument("--bbox_thr", type=float, default=0.3)
    ap.add_argument("--frame_rate", type=int, default=25)
    ap.add_argument("--tracker", type=str, default="none", choices=["none", "bytetrack", "botsort"])
    ap.add_argument("--packed_ch_order", type=str, default="RGB", choices=["RGB", "BGR"])
    ap.add_argument("--vis", nargs="?", const="video", default="none", choices=["none", "image", "video"])
    ap.add_argument("--vis_bg", type=str, default="recon", choices=["recon", "sum"])
    ap.add_argument("--preprocessor_override", type=str, default="none", choices=["none", "sum", "ppb", "stea"])
    ap.add_argument("--spad_subsampling", type=int, default=320)
    ap.add_argument("--cube_chunk_t", type=int, default=0)
    ap.add_argument("--cube_chunk_stride", type=int, default=0)
    ap.add_argument("--tail_pad", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--ppb_bocpd_gamma", type=float, default=5e-4)
    ap.add_argument("--ppb_quantile", type=float, default=1.0)
    ap.add_argument("--ppb_normalize", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ppb_min_filter_size", type=int, default=7)
    ap.add_argument("--stea_fast_window", type=int, default=16)
    ap.add_argument("--stea_slow_window", type=int, default=128)
    ap.add_argument("--stea_temporal_window", type=int, default=5)
    ap.add_argument("--stea_fast_tau", type=float, default=6.0)
    ap.add_argument("--stea_motion_sharpness", type=float, default=60.0)
    ap.add_argument("--stea_motion_threshold", type=float, default=0.05)
    ap.add_argument("--stea_stable_prior", type=float, default=16.0)
    ap.add_argument("--stea_normalize", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--stea_quantile", type=float, default=1.0)
    return ap.parse_args()


def _preprocessor_kwargs(args) -> dict:
    if args.preprocessor_override == "sum":
        return {"subsampling": int(args.spad_subsampling)}
    if args.preprocessor_override == "ppb":
        return {
            "subsampling": int(args.spad_subsampling),
            "bocpd_gamma": float(args.ppb_bocpd_gamma),
            "normalize": bool(args.ppb_normalize),
            "quantile": float(args.ppb_quantile),
            "min_filter_size": int(args.ppb_min_filter_size),
        }
    return {
        "subsampling": int(args.spad_subsampling),
        "fast_window": int(args.stea_fast_window),
        "slow_window": int(args.stea_slow_window),
        "temporal_window": int(args.stea_temporal_window),
        "fast_tau": float(args.stea_fast_tau),
        "motion_sharpness": float(args.stea_motion_sharpness),
        "motion_threshold": float(args.stea_motion_threshold),
        "stable_prior": float(args.stea_stable_prior),
        "normalize": bool(args.stea_normalize),
        "quantile": float(args.stea_quantile),
    }


def _save_video(frames: list, out_path: Path, frame_rate: int) -> None:
    if not frames:
        return
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(frame_rate), (w, h))
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def main():
    args = parse_args()
    device = resolve_device(args.device)
    payload = torch.load(args.ckpt, map_location="cpu")
    meta = dict(payload.get("meta", {}))

    det_config = meta.get("det_config")
    det_checkpoint = meta.get("det_checkpoint")
    if not det_config or not det_checkpoint:
        raise KeyError(f"Checkpoint {args.ckpt} is missing det_config/det_checkpoint metadata")

    model = SpadRTMDetModel(
        det_config=det_config,
        det_checkpoint=det_checkpoint,
        preprocessor=payload.get("preprocessor_name", meta.get("preprocessor_name", "sum")),
        preprocessor_kwargs=meta.get("preprocessor_kwargs", {}),
        plugin=payload.get("plugin_name", meta.get("plugin_name", "none")),
        plugin_kwargs=meta.get("plugin_kwargs", {}),
        freeze_detector=True,
        device=device,
    )
    model.load_spad_state(payload)
    model.to(device)
    model.eval()

    if args.preprocessor_override != "none":
        model.preprocessor_name = args.preprocessor_override
        model.preprocessor = build_preprocessor(
            args.preprocessor_override,
            subsampling=args.spad_subsampling,
            extra_kwargs=_preprocessor_kwargs(args),
        ).to(device)

    model_name = model_name_from_ckpt(Path(args.ckpt))
    test_name = default_test_name_from_json(Path(args.test_json))
    pred_root = eval_dir(model_name, test_name)
    pred_root.mkdir(parents=True, exist_ok=True)
    save_vis = args.vis != "none"
    vis_root = vis_dir(model_name, test_name) if save_vis else None
    if vis_root is not None:
        vis_root.mkdir(parents=True, exist_ok=True)

    specs = sample_specs_from_json(args.test_json)
    default_output_frames = int(meta.get("output_frames", 1) or 1)
    default_subsampling = int(meta.get("spad_subsampling", getattr(model.preprocessor, "subsampling", args.spad_subsampling)) or 1)
    chunk_t = int(args.cube_chunk_t) if int(args.cube_chunk_t) > 0 else default_output_frames * default_subsampling
    chunk_stride = int(args.cube_chunk_stride) if int(args.cube_chunk_stride) > 0 else chunk_t
    names = {0: "hand"}

    for spec in tqdm(specs, desc="SPAD det model"):
        sample_name = spec["sample_name"]
        tracker = init_tracker(args.tracker, frame_rate=args.frame_rate)
        sample_path = Path(spec["sample_path"])
        sample_payload = {
            "sample_name": sample_name,
            "checkpoint": str(args.ckpt),
            "tracker": args.tracker,
            "videos": [],
        }
        sample_vis_frames = []
        global_frame_idx = 0

        for video_idx, source in enumerate(iter_raw_video_sources_from_sample_path(sample_path)):
            total_bins = video_num_bins(source)
            video_record = {"video_idx": int(video_idx), "chunks": []}

            for chunk_idx, t0 in enumerate(range(0, total_bins, chunk_stride)):
                t1 = min(total_bins, t0 + chunk_t)
                raw_chunk = slice_raw_chunk(source, t0, t1, packed_ch_order=args.packed_ch_order)
                raw_chunk = prepare_raw_chunk_for_spad(raw_chunk, chunk_t=chunk_t, tail_pad_full=bool(args.tail_pad))
                if raw_chunk is None:
                    continue

                with torch.inference_mode():
                    preds = model.predict_from_raw(
                        torch.from_numpy(raw_chunk).unsqueeze(0),
                        packed_nch=int(source.packed_nch),
                        score_thr=float(args.bbox_thr),
                    )
                recon_frames = model.spad_last_recon_frames[:, 0].detach().float().cpu().permute(0, 2, 3, 1).numpy()
                chunk_record = {
                    "chunk_idx": int(chunk_idx),
                    "chunk_start_bin": int(t0),
                    "chunk_end_bin": int(t1),
                    "subsampling": int(getattr(model.preprocessor, "subsampling", 1) or 1),
                    "frames": [],
                }

                for output_frame_idx, pred in enumerate(preds):
                    frame_bgr = np.ascontiguousarray(np.clip(recon_frames[output_frame_idx], 0.0, 1.0)[:, :, ::-1] * 255.0).astype(
                        "uint8"
                    )
                    result = result_from_detection(
                        pred.pred_instances.bboxes.detach().cpu().numpy() if len(pred.pred_instances) else np.empty((0, 4), dtype=np.float32),
                        pred.pred_instances.scores.detach().cpu().numpy() if len(pred.pred_instances) else np.empty((0,), dtype=np.float32),
                        pred.pred_instances.labels.detach().cpu().numpy() if len(pred.pred_instances) else np.empty((0,), dtype=np.int64),
                        orig_img_bgr=frame_bgr,
                        path=f"{sample_name}_frame{global_frame_idx:06d}.png",
                        names=names,
                    )
                    result = apply_tracker(result, tracker)
                    t_indices = getattr(model, "spad_t_index_ll", [])
                    source_bin = int(t0 + (t_indices[output_frame_idx] if output_frame_idx < len(t_indices) else t1 - t0))
                    chunk_record["frames"].append(
                        frame_record_from_result(
                            result,
                            global_frame_idx=global_frame_idx,
                            video_idx=video_idx,
                            chunk_idx=chunk_idx,
                            chunk_start=t0,
                            chunk_end=t1,
                            output_frame_idx=output_frame_idx,
                            source_bin=source_bin,
                        )
                    )
                    if save_vis and vis_root is not None:
                        vis_frame, _ = build_vis_frame(
                            result,
                            vis_bg=args.vis_bg,
                            raw_chunk=raw_chunk,
                            packed_nch=int(source.packed_nch),
                        )
                        if args.vis == "image":
                            sample_frame_dir = vis_root / sample_name
                            sample_frame_dir.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(sample_frame_dir / f"{global_frame_idx:06d}.png"), vis_frame)
                        else:
                            sample_vis_frames.append(vis_frame)
                    global_frame_idx += 1

                video_record["chunks"].append(chunk_record)

            sample_payload["videos"].append(video_record)

        save_prediction_json(sample_payload, pred_root / f"{sample_name}.json")
        if save_vis and args.vis == "video" and vis_root is not None and sample_vis_frames:
            _save_video(sample_vis_frames, vis_root / f"{sample_name}.mp4", frame_rate=args.frame_rate)

    summary = evaluate_predictions(
        split_json=args.test_json,
        pred_dir=pred_root,
        pred_bbox_format="xyxy",
        gt_bbox_format="xyxy",
        gt_format="gendata",
        align_gt="time",
        spad_per_gt=float(getattr(model.preprocessor, "subsampling", args.spad_subsampling)),
        class_aware=False,
    )
    with (pred_root.parent / f"{pred_root.name}.summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=json_default)


if __name__ == "__main__":
    main()
