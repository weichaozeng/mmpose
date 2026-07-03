from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from . import ensure_local_ultralytics

ensure_local_ultralytics()

from ultralytics.data.spad_packed import infer_packed_nch, packed_frames_to_raw_video
from ultralytics.data.spad_pose_dataset import load_visionsim_split_json


@dataclass(frozen=True)
class SpadDetWindow:
    name: str
    gt_ann_path: Path
    spad_path: Path
    gt_start: int
    output_frames: int
    spad_step: int


class SpadDetDataset(Dataset):
    """SPAD detection dataset that emits raw windows plus bbox supervision only.

    This mirrors the window construction used by the Ultralytics SPAD pose dataset
    while adapting the return format to detection-only training.
    """

    HAND_TO_CLASS = {"left_hand": 0, "right_hand": 0}

    def __init__(
        self,
        samples: list[dict[str, str]],
        *,
        output_frames: int = 4,
        spad_bins_per_gt: int = 64,
        spad_step: int | None = None,
        stride_frames: int | None = None,
        packed_ch_order: str = "RGB",
    ) -> None:
        if not samples:
            raise ValueError("samples must be a non-empty list")

        self.output_frames = int(output_frames)
        self.spad_bins_per_gt = int(spad_bins_per_gt)
        self.spad_step = int(spad_step or spad_bins_per_gt)
        self.stride_frames = int(stride_frames or output_frames)
        self.packed_ch_order = packed_ch_order.upper()

        if self.output_frames <= 0:
            raise ValueError(f"output_frames must be > 0, got {self.output_frames}")
        if self.spad_bins_per_gt <= 0:
            raise ValueError(f"spad_bins_per_gt must be > 0, got {self.spad_bins_per_gt}")
        if self.spad_step <= 0:
            raise ValueError(f"spad_step must be > 0, got {self.spad_step}")
        if self.stride_frames <= 0:
            raise ValueError(f"stride_frames must be > 0, got {self.stride_frames}")

        self.sample_records = {rec["id"]: rec for rec in samples}
        self.video_names = sorted(self.sample_records)
        self.annotations = {name: self._load_annotation(name) for name in self.video_names}
        self.windows = self._build_windows()
        if not self.windows:
            raise RuntimeError(f"No SPAD detection windows found for {len(self.video_names)} samples")

    @classmethod
    def from_split_json(cls, split_json: str | Path, **kwargs) -> "SpadDetDataset":
        return cls(load_visionsim_split_json(split_json), **kwargs)

    def _load_annotation(self, name: str) -> dict[str, Any]:
        path = Path(self.sample_records[name]["gt"])
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _build_windows(self) -> list[SpadDetWindow]:
        windows: list[SpadDetWindow] = []
        for name in self.video_names:
            ann = self.annotations[name]
            n_gt = len(ann)
            last_gt_offset = self.output_frames * self.spad_step / self.spad_bins_per_gt
            max_start = int(np.floor((n_gt - 1) - last_gt_offset))
            if max_start < 0:
                continue
            spad_path = Path(self.sample_records[name]["spad"])
            gt_ann_path = Path(self.sample_records[name]["gt"])
            for gt_start in range(0, max_start + 1, self.stride_frames):
                windows.append(
                    SpadDetWindow(
                        name=name,
                        gt_ann_path=gt_ann_path,
                        spad_path=spad_path,
                        gt_start=gt_start,
                        output_frames=self.output_frames,
                        spad_step=self.spad_step,
                    )
                )
        return windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        window = self.windows[index]
        raw_video, packed_nch = self._load_raw_window(window)
        frame_hw = tuple(map(int, raw_video.shape[1:3]))
        labels = self._labels_for_window(window, frame_hw=frame_hw)
        return {
            "img": torch.from_numpy(raw_video),
            "packed_nch": int(packed_nch),
            "cls": labels["cls"],
            "bboxes": labels["bboxes"],
            "batch_idx": labels["batch_idx"],
            "frame_gt_indices": labels["frame_gt_indices"],
            "im_file": f"{window.name}:{window.gt_start}",
            "output_frames": window.output_frames,
            "ori_shape": frame_hw,
            "raw_shape": frame_hw,
            "sample_name": window.name,
        }

    def _load_raw_window(self, window: SpadDetWindow) -> tuple[np.ndarray, int]:
        spad_start = window.gt_start * self.spad_bins_per_gt
        spad_len = window.output_frames * window.spad_step
        spad_end = spad_start + spad_len

        arr = np.load(window.spad_path, mmap_mode="r")
        if spad_end > arr.shape[0]:
            raise IndexError(f"SPAD slice [{spad_start}:{spad_end}] exceeds {window.spad_path} shape {arr.shape}")

        packed = np.asarray(arr[spad_start:spad_end])
        packed_nch = infer_packed_nch(arr)
        raw = packed_frames_to_raw_video(packed, ch_order=self.packed_ch_order)
        return raw.astype(np.uint8, copy=False), packed_nch

    def _labels_for_window(self, window: SpadDetWindow, *, frame_hw: tuple[int, int]) -> dict[str, Any]:
        ann = self.annotations[window.name]
        cls_ll: list[list[float]] = []
        bbox_ll: list[list[float]] = []
        batch_idx_ll: list[list[float]] = []
        gt_indices: list[float] = []

        for out_i in range(window.output_frames):
            gt_time = window.gt_start + ((out_i + 1) * window.spad_step / self.spad_bins_per_gt)
            gt_indices.append(float(gt_time))
            for hand_name, cls_id in self.HAND_TO_CLASS.items():
                hand = self._interpolate_hand_annotation(ann, gt_time, hand_name)
                if not hand:
                    continue
                cls_ll.append([float(cls_id)])
                bbox_ll.append(self._clip_xyxy(hand["bbox"], frame_hw=frame_hw))
                batch_idx_ll.append([float(out_i)])

        if cls_ll:
            cls = torch.tensor(cls_ll, dtype=torch.long)
            bboxes = torch.tensor(bbox_ll, dtype=torch.float32)
            batch_idx = torch.tensor(batch_idx_ll, dtype=torch.long)
        else:
            cls = torch.zeros((0, 1), dtype=torch.long)
            bboxes = torch.zeros((0, 4), dtype=torch.float32)
            batch_idx = torch.zeros((0, 1), dtype=torch.long)

        return {
            "cls": cls,
            "bboxes": bboxes,
            "batch_idx": batch_idx,
            "frame_gt_indices": torch.tensor(gt_indices, dtype=torch.float32),
        }

    def _interpolate_hand_annotation(self, ann: dict[str, Any], gt_time: float, hand_name: str):
        lo = int(np.floor(gt_time))
        hi = int(np.ceil(gt_time))
        alpha = float(gt_time - lo)
        lo_hand = ann.get(f"frame_{lo:06d}.png", {}).get(hand_name)
        hi_hand = ann.get(f"frame_{hi:06d}.png", {}).get(hand_name)
        if lo_hand is None and hi_hand is None:
            return None
        if hi_hand is None or alpha == 0.0:
            return lo_hand
        if lo_hand is None:
            return hi_hand

        bbox = (1.0 - alpha) * np.asarray(lo_hand["bbox"], dtype=np.float32) + alpha * np.asarray(
            hi_hand["bbox"], dtype=np.float32
        )
        return {"bbox": bbox.tolist()}

    @staticmethod
    def _clip_xyxy(bbox: Any, *, frame_hw: tuple[int, int]) -> list[float]:
        h, w = map(int, frame_hw)
        x1, y1, x2, y2 = [float(x) for x in bbox]
        x1 = min(max(x1, 0.0), float(w))
        y1 = min(max(y1, 0.0), float(h))
        x2 = min(max(x2, x1), float(w))
        y2 = min(max(y2, y1), float(h))
        return [x1, y1, x2, y2]

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        new_batch: dict[str, Any] = {}
        new_batch["img"] = torch.stack([b["img"] for b in batch], 0)
        new_batch["cls"] = torch.cat([b["cls"] for b in batch], 0)
        new_batch["bboxes"] = torch.cat([b["bboxes"] for b in batch], 0)

        batch_idx = []
        t_offset = 0
        for b in batch:
            idx = b["batch_idx"].clone()
            if idx.numel():
                idx += t_offset
            batch_idx.append(idx)
            t_offset += int(b["output_frames"])
        new_batch["batch_idx"] = torch.cat(batch_idx, 0) if batch_idx else torch.zeros((0, 1), dtype=torch.long)

        new_batch["frame_gt_indices"] = [b["frame_gt_indices"] for b in batch]
        new_batch["im_file"] = [b["im_file"] for b in batch]
        new_batch["sample_name"] = [b["sample_name"] for b in batch]
        new_batch["output_frames"] = [b["output_frames"] for b in batch]
        new_batch["packed_nch"] = [int(b["packed_nch"]) for b in batch]
        new_batch["ori_shape"] = [tuple(map(int, b["ori_shape"])) for b in batch]
        new_batch["raw_shape"] = [tuple(map(int, b["raw_shape"])) for b in batch]
        return new_batch
