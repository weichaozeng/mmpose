from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch

from . import ensure_local_ultralytics

ensure_local_ultralytics()

from ultralytics.data.spad_packed import (
    infer_packed_nch,
    is_packed_spad,
    packed_frames_to_raw_video,
    raw_chunk_plane,
    raw_hwt_to_rgb_float,
    raw_plane_to_photon_cube,
    raw_video_mean_to_rgb_u8,
)
from ultralytics.engine.results import Results
from ultralytics.models.yolo.pose.spad_preprocessors import build_spad_preprocessor
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

_TEST_ROOT = Path(__file__).resolve().parents[2] / "Test"
if str(_TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(_TEST_ROOT))
from preprocess import evaluate_split_json  # noqa: E402


COLOR_BOX = (0, 0, 255)


@dataclass(frozen=True)
class RawVideoSource:
    array: np.ndarray
    layout: str
    packed_nch: int = 4


def _np_load(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r")


def _looks_like_hwt(arr: np.ndarray) -> bool:
    return arr.ndim == 3 and arr.shape[0] == arr.shape[1] and arr.shape[2] != arr.shape[1]


def video_sources_from_array(arr: np.ndarray) -> list[RawVideoSource]:
    if is_packed_spad(arr):
        return [RawVideoSource(arr, "packed", packed_nch=infer_packed_nch(arr))]
    if arr.ndim == 4 and arr.shape[-1] == 1:
        return [RawVideoSource(arr, "thwc1", packed_nch=4)]
    if arr.ndim == 3:
        return [RawVideoSource(arr, "hwt" if _looks_like_hwt(arr) else "thw", packed_nch=4)]
    if arr.ndim == 4:
        return [RawVideoSource(arr[i], "hwt", packed_nch=4) for i in range(arr.shape[0])]
    raise ValueError(f"Unsupported input shape: {arr.shape}")


def iter_raw_video_sources_from_sample_path(in_path: Path):
    if in_path.is_dir():
        files = sorted([p for p in in_path.iterdir() if p.suffix.lower() == ".npy"])
        for p in files:
            yield from video_sources_from_array(_np_load(p))
        return
    if in_path.suffix.lower() == ".npy":
        yield from video_sources_from_array(_np_load(in_path))
        return
    raise ValueError(f"Unsupported input path: {in_path}")


def video_num_bins(source: RawVideoSource) -> int:
    if source.layout in {"packed", "thwc1", "thw"}:
        return int(source.array.shape[0])
    if source.layout == "hwt":
        return int(source.array.shape[2])
    raise ValueError(f"Unsupported source layout: {source.layout}")


def slice_raw_chunk(source: RawVideoSource, t0: int, t1: int, *, packed_ch_order: str) -> np.ndarray:
    if source.layout == "packed":
        packed = np.asarray(source.array[t0:t1])
        return packed_frames_to_raw_video(packed, ch_order=packed_ch_order)
    if source.layout == "thwc1":
        return np.ascontiguousarray(source.array[t0:t1].astype(np.uint8, copy=False))
    if source.layout == "thw":
        return np.ascontiguousarray(source.array[t0:t1, :, :, None].astype(np.uint8, copy=False))
    if source.layout == "hwt":
        return np.ascontiguousarray(np.transpose(source.array[:, :, t0:t1], (2, 0, 1))[:, :, :, None].astype(np.uint8, copy=False))
    raise ValueError(f"Unsupported source layout: {source.layout}")


def _pad_raw_chunk_repeat_last(raw_chunk: np.ndarray, target_t: int) -> np.ndarray:
    if raw_chunk.shape[0] >= target_t or raw_chunk.shape[0] == 0:
        return raw_chunk
    pad_t = int(target_t) - int(raw_chunk.shape[0])
    return np.ascontiguousarray(np.concatenate((raw_chunk, np.repeat(raw_chunk[-1:], pad_t, axis=0)), axis=0))


def prepare_raw_chunk_for_spad(raw_chunk: np.ndarray, *, chunk_t: int, tail_pad_full: bool) -> np.ndarray | None:
    if raw_chunk.shape[0] == 0:
        return None
    if raw_chunk.shape[0] < chunk_t and not tail_pad_full:
        return None
    if tail_pad_full and raw_chunk.shape[0] < chunk_t:
        raw_chunk = _pad_raw_chunk_repeat_last(raw_chunk, chunk_t)
    return raw_chunk


def resolve_device(device_arg: str) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def recon_t_indices(t_raw: int, subsampling: int, num_frames: int) -> list[int]:
    if num_frames <= 0 or t_raw <= 0:
        return []
    subsampling = max(int(subsampling), 1)
    t_raw = int(t_raw)
    if t_raw < subsampling:
        return [t_raw][:num_frames]
    full = t_raw // subsampling
    idx = [(i + 1) * subsampling for i in range(full)]
    if t_raw % subsampling != 0:
        idx.append(t_raw)
    return idx[:num_frames]


def build_preprocessor(name: str, *, subsampling: int, extra_kwargs: dict[str, Any] | None = None):
    kwargs = dict(extra_kwargs or {})
    kwargs.setdefault("subsampling", int(subsampling))
    return build_spad_preprocessor(name, kwargs=kwargs)


def process_window_with_preprocessor(
    preprocessor_name: str,
    preprocessor,
    raw_chunk: np.ndarray,
    *,
    packed_nch: int,
    device: torch.device,
    clear_states: bool,
) -> tuple[torch.Tensor, list[int]]:
    plane_thw = raw_chunk_plane(raw_chunk, packed_nch=packed_nch)
    photon_cube = raw_plane_to_photon_cube(plane_thw, device=device, as_bool=True)
    recons = preprocessor.process_photon_cube(photon_cube, clear_states=clear_states)
    frames = raw_hwt_to_rgb_float(recons.float(), packed_nch=int(packed_nch))
    if hasattr(preprocessor, "recon_t_indices"):
        t_index_ll = list(preprocessor.recon_t_indices(int(photon_cube.shape[2]), int(frames.shape[0])))
    else:
        subsampling = int(getattr(preprocessor, "subsampling", 1) or 1)
        t_index_ll = recon_t_indices(int(photon_cube.shape[2]), subsampling, int(frames.shape[0]))
    return frames.contiguous(), t_index_ll


def raw_sum_bgr(raw_video: np.ndarray, *, packed_nch: int) -> np.ndarray:
    rgb = raw_video_mean_to_rgb_u8(raw_video, packed_nch=int(packed_nch))
    return np.ascontiguousarray(rgb[:, :, ::-1])


def rgb_frames_to_bgr_u8(frames_tchw: torch.Tensor) -> list[np.ndarray]:
    rgb = frames_tchw.detach().float().cpu().permute(0, 2, 3, 1).numpy()
    out = []
    for frame in rgb:
        bgr_u8 = (np.clip(frame, 0.0, 1.0)[:, :, ::-1] * 255.0).round().astype(np.uint8)
        out.append(np.ascontiguousarray(bgr_u8))
    return out


def resize_to_shape_bgr(img_bgr: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    target_h, target_w = map(int, shape_hw)
    if img_bgr.shape[:2] == (target_h, target_w):
        return np.ascontiguousarray(img_bgr.copy())
    return cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)


def result_from_detection(
    bboxes_xyxy: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    orig_img_bgr: np.ndarray,
    path: str,
    names: dict[int, str] | None = None,
) -> Results:
    names = names or {0: "hand"}
    if len(bboxes_xyxy) == 0:
        boxes = torch.zeros((0, 6), dtype=torch.float32)
    else:
        boxes = torch.as_tensor(
            np.concatenate(
                [
                    np.asarray(bboxes_xyxy, dtype=np.float32),
                    np.asarray(scores, dtype=np.float32)[:, None],
                    np.asarray(labels, dtype=np.float32)[:, None],
                ],
                axis=1,
            ),
            dtype=torch.float32,
        )
    return Results(orig_img=orig_img_bgr, path=path, names=names, boxes=boxes)


def filter_detector_predictions(
    pred_instances,
    *,
    bbox_thr: float,
    nms_fn,
    nms_thr: float,
    hand_class_ids: Iterable[int] = (0,),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_np = pred_instances.cpu().numpy()
    if len(pred_np.bboxes) == 0:
        empty = np.empty((0, 4), dtype=np.float32)
        return empty, np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

    bboxes = np.concatenate((pred_np.bboxes, pred_np.scores[:, None]), axis=1)
    label_mask = np.zeros(len(bboxes), dtype=np.uint8)
    for cat_id in hand_class_ids:
        label_mask = np.logical_or(label_mask, pred_np.labels == cat_id)
    bboxes = bboxes[np.logical_and(label_mask, pred_np.scores > bbox_thr)]
    keep = nms_fn(bboxes, nms_thr)
    if len(keep) == 0:
        empty = np.empty((0, 4), dtype=np.float32)
        return empty, np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)
    filtered = bboxes[keep]
    kept_labels = pred_np.labels[np.logical_and(label_mask, pred_np.scores > bbox_thr)][keep]
    return filtered[:, :4], filtered[:, 4], kept_labels.astype(np.int64)


def init_tracker(tracker_name: str, *, frame_rate: int):
    if tracker_name in {"", "none", None}:
        return None
    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(f"{tracker_name}.yaml")))
    return TRACKER_MAP[cfg.tracker_type](args=cfg, frame_rate=frame_rate)


def apply_tracker(result: Results, tracker) -> Results:
    if tracker is None:
        if result.boxes is not None and len(result.boxes):
            track_ids = torch.arange(len(result.boxes), device=result.boxes.data.device, dtype=result.boxes.data.dtype)
            result.update(boxes=torch.cat((result.boxes.data, track_ids[:, None]), dim=1))
        return result

    det = result.boxes.cpu().numpy()
    tracks = tracker.update(det, result.orig_img, getattr(result, "feats", None))
    if len(tracks) == 0:
        result.update(boxes=torch.zeros((0, 7), device=result.boxes.data.device))
        return result
    idx = tracks[:, -1].astype(int)
    tracked = result[idx]
    tracked.update(boxes=torch.as_tensor(tracks[:, :-1], device=result.boxes.data.device))
    return tracked


def detections_from_result(result: Results) -> list[dict[str, Any]]:
    if result.boxes is None or not len(result.boxes):
        return []
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()
    track_ids = result.boxes.id
    track_ids_np = np.arange(len(result.boxes), dtype=np.int64) if track_ids is None else track_ids.cpu().numpy()
    names = result.names if isinstance(result.names, dict) else {i: str(v) for i, v in enumerate(result.names)}
    detections: list[dict[str, Any]] = []
    for det_idx in range(len(boxes)):
        cls_id = int(classes[det_idx])
        detections.append(
            {
                "det_idx": int(det_idx),
                "track_id": int(track_ids_np[det_idx]),
                "bbox_xyxy": boxes[det_idx].astype(float).tolist(),
                "score": float(scores[det_idx]),
                "cls": cls_id,
                "class_name": names.get(cls_id, str(cls_id)),
            }
        )
    return detections


def frame_record_from_result(
    result: Results,
    *,
    global_frame_idx: int,
    video_idx: int,
    chunk_idx: int,
    chunk_start: int,
    chunk_end: int,
    output_frame_idx: int,
    source_bin: int,
) -> dict[str, Any]:
    image_shape = None
    if getattr(result, "orig_img", None) is not None:
        h, w = result.orig_img.shape[:2]
        image_shape = [int(h), int(w)]
    return {
        "frame_idx": int(global_frame_idx),
        "video_idx": int(video_idx),
        "chunk_idx": int(chunk_idx),
        "chunk_start_bin": int(chunk_start),
        "chunk_end_bin": int(chunk_end),
        "output_frame_idx": int(output_frame_idx),
        "source_bin": int(source_bin),
        "source_time_index": float(source_bin),
        "image_shape": image_shape,
        "detections": detections_from_result(result),
    }


def json_default(value: Any):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_prediction_json(payload: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=json_default)


def draw_bbox(img_bgr: np.ndarray, track_id: int, box_xyxyc: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2, conf = box_xyxyc
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    text = f"ID:{int(track_id)} {float(conf):.2f}"
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), COLOR_BOX, 2)
    cv2.rectangle(img_bgr, (x1, y1), (x1 + tw, y1 + th + baseline), COLOR_BOX, -1)
    cv2.putText(img_bgr, text, (x1, y1 + baseline + baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img_bgr


def build_vis_frame(result: Results, *, vis_bg: str, raw_chunk: np.ndarray, packed_nch: int) -> tuple[np.ndarray, np.ndarray]:
    recon = (
        np.ascontiguousarray(result.orig_img.copy())
        if getattr(result, "orig_img", None) is not None
        else np.zeros((512, 512, 3), dtype=np.uint8)
    )
    if vis_bg == "recon" and getattr(result, "orig_img", None) is not None:
        vis = recon.copy()
    else:
        vis = resize_to_shape_bgr(raw_sum_bgr(raw_chunk, packed_nch=packed_nch), recon.shape[:2])

    if result.boxes is not None and len(result.boxes):
        track_ids = result.boxes.id
        if track_ids is None:
            track_ids = torch.arange(len(result.boxes), device=result.boxes.data.device)
        track_id = track_ids.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        box_confs = result.boxes.conf.cpu().numpy()
        for j, tid in enumerate(track_id):
            vis = draw_bbox(vis, int(tid), np.concatenate([boxes[j], [box_confs[j]]], axis=0))
    return vis, recon


def default_test_name_from_json(test_json: Path) -> str:
    return test_json.stem


def model_name_from_ckpt(ckpt: Path) -> str:
    if ckpt.parent.name == "weights":
        return ckpt.parent.parent.name
    return ckpt.parent.name


def eval_dir(model_name: str, test_name: str) -> Path:
    return Path("Evals") / model_name / test_name


def vis_dir(model_name: str, test_name: str) -> Path:
    return Path("Vis") / model_name / test_name


def sample_specs_from_json(test_json: Path | str) -> list[dict[str, Any]]:
    from ultralytics.data.spad_pose_dataset import load_visionsim_split_json

    specs = []
    for record in load_visionsim_split_json(test_json):
        spad_path = Path(record["spad"])
        sample_name = str(record.get("name") or spad_path.stem)
        specs.append({"sample_name": sample_name, "sample_path": spad_path, "record": record})
    return specs


def evaluate_predictions(
    *,
    split_json: Path | str,
    pred_dir: Path | str,
    pred_bbox_format: str = "xyxy",
    gt_bbox_format: str = "xyxy",
    gt_format: str = "gendata",
    align_gt: str = "time",
    spad_per_gt: float | None = None,
    pred_bin_offset: float = 0.0,
    class_aware: bool = False,
) -> dict[str, Any]:
    return evaluate_split_json(
        split_json,
        pred_dir,
        pred_bbox_format=pred_bbox_format,
        gt_bbox_format=gt_bbox_format,
        gt_format=gt_format,
        align_gt=align_gt,
        spad_per_gt=spad_per_gt,
        pred_bin_offset=pred_bin_offset,
        class_aware=class_aware,
    )
