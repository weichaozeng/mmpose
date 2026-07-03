from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import SpadDetDataset
from .infer_utils import (
    apply_tracker,
    eval_dir,
    evaluate_predictions,
    frame_record_from_result,
    init_tracker,
    json_default,
    result_from_detection,
    save_prediction_json,
)
from .model import SpadRTMDetModel


@dataclass
class TrainerState:
    epoch: int = 0
    best_metric: float = float("-inf")
    global_step: int = 0


class SpadRTMDetTrainer:
    def __init__(self, args: Any) -> None:
        self.args = args
        self.device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.save_dir = Path(args.project) / args.name
        self.weights_dir = self.save_dir / "weights"
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.state = TrainerState()

        self.train_dataset = SpadDetDataset.from_split_json(
            args.train_json,
            output_frames=args.spad_output_frames,
            spad_bins_per_gt=args.spad_bins_per_gt,
            spad_step=args.spad_subsampling,
            stride_frames=args.spad_stride_frames,
            packed_ch_order=args.spad_packed_ch_order,
        )
        self.test_dataset = SpadDetDataset.from_split_json(
            args.test_json,
            output_frames=args.spad_output_frames,
            spad_bins_per_gt=args.spad_bins_per_gt,
            spad_step=args.spad_subsampling,
            stride_frames=args.spad_stride_frames,
            packed_ch_order=args.spad_packed_ch_order,
        )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=args.batch,
            shuffle=True,
            num_workers=args.workers,
            collate_fn=self.train_dataset.collate_fn,
        )

        plugin_kwargs = {
            "state_dim": args.ssd_state_dim,
            "head_dim": args.ssd_head_dim,
            "reduce_ratio": args.spatial_reduce_ratio,
            "kernel_size": args.spatial_kernel_size,
            "alpha_init": args.plugin_alpha_init,
            "temporal_core": args.temporal_core,
            "ssd_kwargs": {
                "reference_bin_rate_hz": float(args.spad_bin_rate_hz),
                "current_bin_rate_hz": float(args.spad_bin_rate_hz),
            },
        }

        self.model = SpadRTMDetModel(
            det_config=args.det_config,
            det_checkpoint=args.det_ckpt,
            preprocessor=args.preprocessor,
            preprocessor_kwargs=args.preprocessor_kwargs,
            plugin=args.plugin,
            plugin_kwargs=plugin_kwargs,
            freeze_detector=args.freeze_detector,
            device=self.device,
        ).to(self.device)
        trainable = [p for p in self.model.trainable_parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError(
                "No trainable parameters were found. Use a plugin with learnable parameters, e.g. --plugin temporal_ssd."
            )
        self.optimizer = torch.optim.AdamW(trainable, lr=args.lr0, weight_decay=args.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(int(args.epochs), 1))

        if args.resume:
            self._load_training_state(args.resume)

    def _checkpoint_payload(self) -> dict[str, Any]:
        payload = self.model.export_spad_state()
        payload.update(
            {
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "epoch": self.state.epoch,
                "best_metric": self.state.best_metric,
                "global_step": self.state.global_step,
                "train_args": vars(self.args),
            }
        )
        payload["meta"].update(
            {
                "preprocessor_name": self.args.preprocessor,
                "plugin_name": self.args.plugin,
                "output_frames": self.args.spad_output_frames,
                "spad_subsampling": self.args.spad_subsampling,
                "spad_bins_per_gt": self.args.spad_bins_per_gt,
                "spad_stride_frames": self.args.spad_stride_frames,
                "packed_ch_order": self.args.spad_packed_ch_order,
            }
        )
        return payload

    def _save_checkpoint(self, name: str) -> Path:
        path = self.weights_dir / name
        torch.save(self._checkpoint_payload(), path)
        return path

    def _load_training_state(self, ckpt_path: str | Path) -> None:
        payload = torch.load(ckpt_path, map_location="cpu")
        self.model.load_spad_state(payload)
        if "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        if "scheduler" in payload:
            self.scheduler.load_state_dict(payload["scheduler"])
        self.state.epoch = int(payload.get("epoch", 0))
        self.state.best_metric = float(payload.get("best_metric", float("-inf")))
        self.state.global_step = int(payload.get("global_step", 0))

    def _set_train_mode(self) -> None:
        self.model.train()
        if self.model.freeze_detector:
            self.model.detector.eval()
        else:
            self.model.detector.train()
        self.model.preprocessor.train()
        self.model.plugin.train()

    def train(self) -> None:
        for epoch in range(self.state.epoch, int(self.args.epochs)):
            self.state.epoch = epoch
            self._train_one_epoch(epoch)
            self.scheduler.step()
            metric = self.evaluate(epoch=epoch)
            self._save_checkpoint("last.pt")
            if metric > self.state.best_metric:
                self.state.best_metric = metric
                self._save_checkpoint("best.pt")

    def _train_one_epoch(self, epoch: int) -> None:
        self._set_train_mode()
        pbar = tqdm(self.train_loader, desc=f"train epoch {epoch + 1}/{self.args.epochs}")
        for batch in pbar:
            self.optimizer.zero_grad(set_to_none=True)
            loss_dict = self.model.loss_from_batch(batch)
            loss = sum(value for key, value in loss_dict.items() if "loss" in key)
            loss.backward()
            self.optimizer.step()
            self.state.global_step += 1
            pbar.set_postfix(loss=float(loss.detach().cpu()))

    @torch.no_grad()
    def evaluate(self, *, epoch: int) -> float:
        self.model.eval()
        self.model.detector.eval()
        tracker_name = "none"
        pred_root = eval_dir(self.args.name, f"epoch_{epoch + 1:03d}")
        pred_root.mkdir(parents=True, exist_ok=True)

        for index in tqdm(range(len(self.test_dataset)), desc=f"eval epoch {epoch + 1}"):
            sample = self.test_dataset[index]
            sample_name = str(sample["sample_name"])
            tracker = init_tracker(tracker_name, frame_rate=int(self.args.frame_rate))
            raw = sample["img"].unsqueeze(0).to(self.device)
            preds = self.model.predict_from_raw(raw, packed_nch=int(sample["packed_nch"]), score_thr=float(self.args.eval_bbox_thr))
            sample_payload = {
                "sample_name": sample_name,
                "checkpoint": "in_memory",
                "tracker": tracker_name,
                "videos": [{"video_idx": 0, "chunks": [{"chunk_idx": 0, "chunk_start_bin": 0, "chunk_end_bin": int(sample["img"].shape[0]), "subsampling": int(self.args.spad_subsampling), "frames": []}]}],
            }
            chunk_frames = sample_payload["videos"][0]["chunks"][0]["frames"]
            recon_frames = self.model.spad_last_recon_frames[:, 0].detach().float().cpu().permute(0, 2, 3, 1).numpy()
            for frame_idx, pred in enumerate(preds):
                frame_bgr = (recon_frames[frame_idx][:, :, ::-1] * 255.0).clip(0, 255).astype("uint8")
                result = result_from_detection(
                    pred.pred_instances.bboxes.detach().cpu().numpy() if len(pred.pred_instances) else np.empty((0, 4), dtype=np.float32),
                    pred.pred_instances.scores.detach().cpu().numpy() if len(pred.pred_instances) else np.empty((0,), dtype=np.float32),
                    pred.pred_instances.labels.detach().cpu().numpy() if len(pred.pred_instances) else np.empty((0,), dtype=np.int64),
                    orig_img_bgr=frame_bgr,
                    path=f"{sample_name}_frame{frame_idx:06d}.png",
                )
                result = apply_tracker(result, tracker)
                t_indices = getattr(self.model, "spad_t_index_ll", [])
                source_bin = int(t_indices[frame_idx] if frame_idx < len(t_indices) else (frame_idx + 1) * int(self.args.spad_subsampling))
                chunk_frames.append(
                    frame_record_from_result(
                        result,
                        global_frame_idx=frame_idx,
                        video_idx=0,
                        chunk_idx=0,
                        chunk_start=0,
                        chunk_end=int(sample["img"].shape[0]),
                        output_frame_idx=frame_idx,
                        source_bin=source_bin,
                    )
                )
            save_prediction_json(sample_payload, pred_root / f"{sample_name}.json")

        summary = evaluate_predictions(
            split_json=self.args.test_json,
            pred_dir=pred_root,
            pred_bbox_format="xyxy",
            gt_bbox_format="xyxy",
            gt_format="gendata",
            align_gt="time",
            spad_per_gt=float(self.args.spad_subsampling),
            class_aware=False,
        )
        with (pred_root.parent / f"{pred_root.name}.summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, default=json_default)
        return float(summary["mean"]["bbox/mAP_50_95"])


def namespace_from_dict(data: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(**data)
