from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from mmpose.evaluation.functional import nms
from mmpose.utils import adapt_mmdet_pipeline
from spad_rtmdet.infer_utils import (
    apply_tracker,
    build_preprocessor,
    build_vis_frame,
    default_test_name_from_json,
    eval_dir,
    filter_detector_predictions,
    frame_record_from_result,
    init_tracker,
    iter_raw_video_sources_from_sample_path,
    model_name_from_ckpt,
    prepare_raw_chunk_for_spad,
    process_window_with_preprocessor,
    resolve_device,
    result_from_detection,
    rgb_frames_to_bgr_u8,
    sample_specs_from_json,
    save_prediction_json,
    slice_raw_chunk,
    video_num_bins,
    vis_dir,
)

try:
    from mmdet.apis import inference_detector, init_detector
    has_mmdet = True
except (ImportError, ModuleNotFoundError):
    has_mmdet = False


def parse_args():
    ap = argparse.ArgumentParser(description="SPAD preprocessor + frozen RTMDet baseline evaluation")
    ap.add_argument("--test_json", type=str, required=True, help="VisionSIM test split JSON")
    ap.add_argument("--det-config", type=str, required=True, help="RTMDet config path")
    ap.add_argument("--det-ckpt", type=str, required=True, help="RTMDet checkpoint path or URL")
    ap.add_argument("--preprocessor", type=str, default="sum", choices=["sum", "ppb", "stea"])
    ap.add_argument("--spad-subsampling", type=int, default=320)
    ap.add_argument("--cube_chunk_t", type=int, default=0, help="If 0, defaults to --spad-subsampling")
    ap.add_argument("--cube_chunk_stride", type=int, default=0, help="If 0, defaults to chunk length")
    ap.add_argument(
        "--tail_pad",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pad the final short chunk to full length. By default, incomplete tail chunks are dropped.",
    )
    ap.add_argument("--packed_ch_order", type=str, default="RGB", choices=["RGB", "BGR"])
    ap.add_argument("--device", type=str, default="", help="Torch device")
    ap.add_argument("--bbox_thr", type=float, default=0.3)
    ap.add_argument("--nms_thr", type=float, default=0.3)
    ap.add_argument(
        "--input_gamma",
        type=float,
        default=1.0,
        help="Optional gamma for detector input after SPAD reconstruction. 1.0 disables gamma correction.",
    )
    ap.add_argument("--frame_rate", type=int, default=25)
    ap.add_argument("--tracker", type=str, default="none", choices=["none", "bytetrack", "botsort"])
    ap.add_argument("--vis", nargs="?", const="video", default="none", choices=["none", "image", "video"])
    ap.add_argument("--vis_bg", type=str, default="recon", choices=["recon", "sum"])
    ap.add_argument("--ppb_bocpd_gamma", type=float, default=5e-4)
    ap.add_argument("--ppb_quantile", type=float, default=1.0)
    ap.add_argument("--ppb_normalize", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ppb_min_filter_size", type=int, default=7)
    ap.add_argument("--stea_fast_window", type=int, default=32)
    ap.add_argument("--stea_slow_window", type=int, default=128)
    ap.add_argument("--stea_temporal_window", type=int, default=5)
    ap.add_argument("--stea_fast_tau", type=float, default=6.0)
    ap.add_argument("--stea_motion_sharpness", type=float, default=60.0)
    ap.add_argument("--stea_motion_threshold", type=float, default=0.07)
    ap.add_argument("--stea_stable_prior", type=float, default=16.0)
    ap.add_argument("--stea_normalize", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--stea_quantile", type=float, default=1.0)
    return ap.parse_args()


def _preprocessor_kwargs(args) -> dict:
    if args.preprocessor == "sum":
        return {"subsampling": int(args.spad_subsampling)}
    if args.preprocessor == "ppb":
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


def _apply_input_gamma(frames_tchw: torch.Tensor, gamma: float) -> torch.Tensor:
    gamma = float(gamma)
    if gamma <= 0:
        raise ValueError(f"--input_gamma must be positive, got {gamma}")
    if abs(gamma - 1.0) < 1e-8:
        return frames_tchw
    return torch.pow(torch.clamp(frames_tchw, 0.0, 1.0), 1.0 / gamma)


def _save_video(frames: list[np.ndarray], out_path: Path, frame_rate: int) -> None:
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
    if not has_mmdet:
        raise RuntimeError("mmdet is required for mmpose/test_det.py")

    args = parse_args()
    device = resolve_device(args.device)
    detector = init_detector(args.det_config, args.det_ckpt, device=str(device))
    detector.cfg = adapt_mmdet_pipeline(detector.cfg)

    preprocessor = build_preprocessor(args.preprocessor, subsampling=args.spad_subsampling, extra_kwargs=_preprocessor_kwargs(args))
    preprocessor = preprocessor.to(device) if hasattr(preprocessor, "to") else preprocessor
    tracker = init_tracker(args.tracker, frame_rate=args.frame_rate)

    ckpt_path = Path(args.det_ckpt)
    model_name = f"{model_name_from_ckpt(ckpt_path)}"
    test_name = f"{default_test_name_from_json(Path(args.test_json))}_{args.preprocessor}"
    pred_root = eval_dir(model_name, test_name)
    pred_root.mkdir(parents=True, exist_ok=True)
    save_vis = args.vis != "none"
    vis_root = vis_dir(model_name, test_name) if save_vis else None
    if vis_root is not None:
        vis_root.mkdir(parents=True, exist_ok=True)

    specs = sample_specs_from_json(args.test_json)
    names = {0: "hand"}
    chunk_t = int(args.cube_chunk_t) if int(args.cube_chunk_t) > 0 else int(args.spad_subsampling)
    chunk_stride = int(args.cube_chunk_stride) if int(args.cube_chunk_stride) > 0 else chunk_t

    for spec in tqdm(specs, desc="SPAD det baseline"):
        sample_name = spec["sample_name"]
        tracker = init_tracker(args.tracker, frame_rate=args.frame_rate)
        sample_path = Path(spec["sample_path"])
        sample_payload = {
            "sample_name": sample_name,
            "preprocessor": args.preprocessor,
            "tracker": args.tracker,
            "subsampling": int(args.spad_subsampling),
            "videos": [],
        }
        sample_vis_frames: list[np.ndarray] = []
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

                frames_tchw, t_index_ll = process_window_with_preprocessor(
                    args.preprocessor,
                    preprocessor,
                    raw_chunk,
                    packed_nch=source.packed_nch,
                    device=device,
                    clear_states=True,
                )
                frames_tchw = _apply_input_gamma(frames_tchw, args.input_gamma)
                frames_bgr = rgb_frames_to_bgr_u8(frames_tchw)
                chunk_record = {
                    "chunk_idx": int(chunk_idx),
                    "chunk_start_bin": int(t0),
                    "chunk_end_bin": int(t1),
                    "subsampling": int(args.spad_subsampling),
                    "frames": [],
                }

                for output_frame_idx, frame_bgr in enumerate(frames_bgr):
                    det_result = inference_detector(detector, frame_bgr)
                    boxes_xyxy, scores, labels = filter_detector_predictions(
                        det_result.pred_instances,
                        bbox_thr=args.bbox_thr,
                        nms_fn=nms,
                        nms_thr=args.nms_thr,
                        hand_class_ids=(0,),
                    )
                    result = result_from_detection(
                        boxes_xyxy,
                        scores,
                        labels,
                        orig_img_bgr=frame_bgr,
                        path=f"{sample_name}_frame{global_frame_idx:06d}.png",
                        names=names,
                    )
                    result = apply_tracker(result, tracker)
                    source_bin = int(t0 + (t_index_ll[output_frame_idx] if output_frame_idx < len(t_index_ll) else t1 - t0))
                    frame_record = frame_record_from_result(
                        result,
                        global_frame_idx=global_frame_idx,
                        video_idx=video_idx,
                        chunk_idx=chunk_idx,
                        chunk_start=t0,
                        chunk_end=t1,
                        output_frame_idx=output_frame_idx,
                        source_bin=source_bin,
                    )
                    chunk_record["frames"].append(frame_record)
                    if save_vis and vis_root is not None:
                        vis_frame, _ = build_vis_frame(
                            result,
                            vis_bg=args.vis_bg,
                            raw_chunk=raw_chunk,
                            packed_nch=source.packed_nch,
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


if __name__ == "__main__":
    main()
