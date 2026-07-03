from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner.checkpoint import load_checkpoint
from mmengine.structures import InstanceData
from torch import nn

from . import ensure_local_ultralytics
from .infer_utils import recon_t_indices

ensure_local_ultralytics()

from ultralytics.data.spad_packed import raw_hwt_to_rgb_float
from ultralytics.models.yolo.pose.spad_plugins import build_spad_plugin
from ultralytics.models.yolo.pose.spad_preprocessors import build_spad_preprocessor

try:
    from mmdet.registry import MODELS
    from mmdet.structures import DetDataSample
except (ImportError, ModuleNotFoundError) as exc:  # pragma: no cover - runtime dependency
    MODELS = None
    DetDataSample = None
    _MMDET_IMPORT_ERROR = exc
else:
    _MMDET_IMPORT_ERROR = None


@dataclass
class PluginContext:
    batch_size: int
    num_frames: int
    t_index_ll: list[int]


class SpadRTMDetModel(nn.Module):
    """SPAD-aware RTMDet wrapper with optional detector-side plugin on P5."""

    def __init__(
        self,
        *,
        det_config: str | Path,
        det_checkpoint: str | Path,
        preprocessor: str = "sum",
        preprocessor_kwargs: dict[str, Any] | None = None,
        plugin: str = "none",
        plugin_kwargs: dict[str, Any] | None = None,
        freeze_detector: bool = True,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        if MODELS is None or DetDataSample is None:
            raise ImportError(
                "SpadRTMDetModel requires mmdet to be installed in the active environment."
            ) from _MMDET_IMPORT_ERROR

        self.det_config_path = str(det_config)
        self.det_checkpoint_path = str(det_checkpoint)
        self.preprocessor_name = str(preprocessor).strip().lower()
        self.preprocessor_kwargs = dict(preprocessor_kwargs or {})
        self.plugin_name = str(plugin).strip().lower()
        self.plugin_kwargs = dict(plugin_kwargs or {})
        self._plugin_build_kwargs = dict(self.plugin_kwargs)
        self.freeze_detector = bool(freeze_detector)
        self.device_override = torch.device(device) if device is not None else None

        self.cfg = Config.fromfile(self.det_config_path)
        init_default_scope(self.cfg.get("default_scope", "mmdet"))
        self.detector = MODELS.build(self.cfg.model)
        load_checkpoint(self.detector, self.det_checkpoint_path, map_location="cpu")
        self.detector.cfg = self.cfg

        self.preprocessor = build_spad_preprocessor(self.preprocessor_name, kwargs=self.preprocessor_kwargs)
        self.spad_packed_nch = 3
        self.spad_last_recon_frames: torch.Tensor | None = None
        self.spad_t_index_ll: list[int] = []
        self._plugin_context: PluginContext | None = None

        p5_channels = int(self.cfg.model.neck.get("out_channels", self.cfg.model.bbox_head.get("in_channels", 64)))
        plugin_build_kwargs = dict(self.plugin_kwargs)
        default_plugin_kwargs = {
            "in_dim": p5_channels,
            "state_dim": int(plugin_build_kwargs.pop("state_dim", 8)),
            "head_dim": int(plugin_build_kwargs.pop("head_dim", max(p5_channels // 4, 1))),
            "reduce_ratio": int(plugin_build_kwargs.pop("reduce_ratio", 2)),
            "kernel_size": int(plugin_build_kwargs.pop("kernel_size", 3)),
            "alpha_init": float(plugin_build_kwargs.pop("alpha_init", 0.0)),
            "temporal_core": str(plugin_build_kwargs.pop("temporal_core", "ssd")),
            "ssd_kwargs": dict(plugin_build_kwargs.pop("ssd_kwargs", {})),
        }
        default_plugin_kwargs.update(plugin_build_kwargs)
        self.plugin = build_spad_plugin(self.plugin_name, **default_plugin_kwargs)
        self._bbox_head_hook = self.detector.bbox_head.register_forward_pre_hook(self._bbox_head_pre_hook)

        if self.freeze_detector:
            for param in self.detector.parameters():
                param.requires_grad = False

        self._sync_trainable_modules()

    def _sync_trainable_modules(self) -> None:
        for param in self.preprocessor.parameters():
            param.requires_grad = True
        for param in self.plugin.parameters():
            param.requires_grad = True

    def trainable_parameters(self):
        params = []
        params.extend([p for p in self.preprocessor.parameters() if p.requires_grad])
        params.extend([p for p in self.plugin.parameters() if p.requires_grad])
        return params

    def export_spad_state(self) -> dict[str, Any]:
        return {
            "preprocessor_name": self.preprocessor_name,
            "preprocessor": self.preprocessor.state_dict(),
            "plugin_name": self.plugin_name,
            "plugin": self.plugin.state_dict(),
            "meta": {
                "det_config": self.det_config_path,
                "det_checkpoint": self.det_checkpoint_path,
                "freeze_detector": self.freeze_detector,
                "preprocessor_kwargs": self.preprocessor_kwargs,
                "plugin_kwargs": self._plugin_build_kwargs,
            },
        }

    def load_spad_state(self, payload: dict[str, Any]) -> None:
        if "preprocessor" in payload:
            self.preprocessor.load_state_dict(payload["preprocessor"], strict=False)
        if "plugin" in payload:
            self.plugin.load_state_dict(payload["plugin"], strict=False)

    def set_spad_bin_rate_hz(
        self,
        *,
        current_bin_rate_hz: float | None = None,
        reference_bin_rate_hz: float | None = None,
    ) -> None:
        if hasattr(self.plugin, "set_bin_rate_hz"):
            self.plugin.set_bin_rate_hz(
                current_bin_rate_hz=current_bin_rate_hz,
                reference_bin_rate_hz=reference_bin_rate_hz,
            )

    def reconstruct_frames(self, raw_video: torch.Tensor, *, packed_nch: int) -> tuple[torch.Tensor, list[int]]:
        """Convert B,T,H,W,1 raw SPAD windows into T,B,3,H,W reconstructed frames."""
        if raw_video.ndim != 5:
            raise ValueError(f"Expected raw_video (B,T,H,W,1), got {tuple(raw_video.shape)}")
        if raw_video.shape[-1] != 1:
            raise ValueError(f"Expected single-channel Bayer raw input, got C={raw_video.shape[-1]}")

        bsz = int(raw_video.shape[0])
        frame_ll = []
        t_index_ll = None
        for bi in range(bsz):
            photon_cube = raw_video[bi, :, :, :, 0].permute(1, 2, 0).contiguous().bool()
            recons = self.preprocessor.process_photon_cube(photon_cube, clear_states=True)
            frames = raw_hwt_to_rgb_float(recons.float(), packed_nch=int(packed_nch))
            frame_ll.append(frames)
            if t_index_ll is None:
                if hasattr(self.preprocessor, "recon_t_indices"):
                    t_index_ll = list(self.preprocessor.recon_t_indices(int(photon_cube.shape[2]), int(frames.shape[0])))
                else:
                    subsampling = int(getattr(self.preprocessor, "subsampling", 1) or 1)
                    t_index_ll = recon_t_indices(int(photon_cube.shape[2]), subsampling, int(frames.shape[0]))

        frame_counts = {frames.shape[0] for frames in frame_ll}
        if len(frame_counts) != 1:
            raise ValueError(f"All batch items must produce the same number of reconstructed frames, got {frame_counts}")

        frames_t_b_c_h_w = torch.stack(frame_ll, dim=1)
        self.spad_last_recon_frames = frames_t_b_c_h_w.detach()
        self.spad_t_index_ll = t_index_ll or []
        return frames_t_b_c_h_w, self.spad_t_index_ll

    @staticmethod
    def _flatten_temporal(frames_t_b_c_h_w: torch.Tensor) -> torch.Tensor:
        t, b, c, h, w = frames_t_b_c_h_w.shape
        return frames_t_b_c_h_w.permute(1, 0, 2, 3, 4).reshape(b * t, c, h, w).contiguous()

    @staticmethod
    def _unflatten_feature_map(x: torch.Tensor, batch_size: int, num_frames: int) -> torch.Tensor:
        bt, c, h, w = x.shape
        expected = batch_size * num_frames
        if bt != expected:
            raise ValueError(f"Expected flattened batch {expected}, got {bt}")
        return x.reshape(batch_size, num_frames, c, h, w).permute(1, 0, 2, 3, 4).contiguous()

    def _bbox_head_pre_hook(self, module, inputs):
        if self._plugin_context is None or self.plugin_name == "none":
            return None
        if len(inputs) != 1:
            return None
        feats = inputs[0]
        if not isinstance(feats, (tuple, list)) or not feats:
            return None
        feat_ll = list(feats)
        last = feat_ll[-1]
        ctx = self._plugin_context
        last_t_b = self._unflatten_feature_map(last, ctx.batch_size, ctx.num_frames)
        last_t_b, out_t_index_ll = self.plugin(last_t_b, ctx.t_index_ll)
        ctx.num_frames = int(last_t_b.shape[0])
        ctx.t_index_ll = list(out_t_index_ll)
        self.spad_t_index_ll = ctx.t_index_ll
        feat_ll[-1] = self._flatten_temporal(last_t_b)
        return (tuple(feat_ll),)

    def build_data_samples(
        self,
        batch: dict[str, Any],
        *,
        num_frames: int,
        image_hw: tuple[int, int],
        device: torch.device,
    ) -> list[DetDataSample]:
        h, w = map(int, image_hw)
        cls = batch["cls"].view(-1).to(device=device)
        bboxes = batch["bboxes"].to(device=device)
        batch_idx = batch["batch_idx"].view(-1).to(device=device)
        total_images = len(batch["sample_name"]) * int(num_frames)
        data_samples: list[DetDataSample] = []
        for img_idx in range(total_images):
            inst = InstanceData()
            mask = batch_idx == img_idx
            if mask.any():
                inst.bboxes = bboxes[mask]
                inst.labels = cls[mask].long()
            else:
                inst.bboxes = bboxes.new_zeros((0, 4))
                inst.labels = torch.zeros((0,), dtype=torch.long, device=device)

            sample = DetDataSample()
            sample.gt_instances = inst
            sample.set_metainfo(
                {
                    "img_id": img_idx,
                    "ori_shape": (h, w),
                    "img_shape": (h, w),
                    "batch_input_shape": (h, w),
                    "scale_factor": (1.0, 1.0),
                    "flip": False,
                    "flip_direction": None,
                }
            )
            data_samples.append(sample)
        return data_samples

    def _pack_detector_batch(self, frames_t_b_c_h_w: torch.Tensor, data_samples: list[DetDataSample], *, training: bool):
        inputs = [img for img in self._flatten_temporal(frames_t_b_c_h_w)]
        packed = self.detector.data_preprocessor({"inputs": inputs, "data_samples": data_samples}, training=training)
        self._plugin_context = PluginContext(
            batch_size=int(frames_t_b_c_h_w.shape[1]),
            num_frames=int(frames_t_b_c_h_w.shape[0]),
            t_index_ll=list(self.spad_t_index_ll),
        )
        return packed

    def loss_from_batch(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        device = self.device_override or next(self.parameters()).device
        raw_video = batch["img"].to(device=device)
        packed_nch = int(batch["packed_nch"][0] if isinstance(batch["packed_nch"], list) else batch["packed_nch"])
        frames_t_b_c_h_w, _ = self.reconstruct_frames(raw_video, packed_nch=packed_nch)
        image_hw = tuple(map(int, frames_t_b_c_h_w.shape[-2:]))
        data_samples = self.build_data_samples(batch, num_frames=int(frames_t_b_c_h_w.shape[0]), image_hw=image_hw, device=device)
        packed = self._pack_detector_batch(frames_t_b_c_h_w, data_samples, training=True)
        try:
            return self.detector.loss(packed["inputs"], packed["data_samples"])
        finally:
            self._plugin_context = None

    @torch.no_grad()
    def predict_from_raw(self, raw_video: torch.Tensor, *, packed_nch: int, score_thr: float | None = None):
        device = self.device_override or next(self.parameters()).device
        raw_video = raw_video.to(device=device)
        frames_t_b_c_h_w, _ = self.reconstruct_frames(raw_video, packed_nch=packed_nch)
        image_hw = tuple(map(int, frames_t_b_c_h_w.shape[-2:]))
        dummy_batch = {
            "cls": torch.zeros((0, 1), dtype=torch.long, device=device),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
            "batch_idx": torch.zeros((0, 1), dtype=torch.long, device=device),
            "sample_name": ["sample"] * int(frames_t_b_c_h_w.shape[1]),
        }
        data_samples = self.build_data_samples(dummy_batch, num_frames=int(frames_t_b_c_h_w.shape[0]), image_hw=image_hw, device=device)
        packed = self._pack_detector_batch(frames_t_b_c_h_w, data_samples, training=False)
        try:
            preds = self.detector.predict(packed["inputs"], packed["data_samples"], rescale=True)
            if score_thr is not None:
                for pred in preds:
                    if hasattr(pred, "pred_instances") and len(pred.pred_instances) > 0:
                        keep = pred.pred_instances.scores > float(score_thr)
                        pred.pred_instances = pred.pred_instances[keep]
            return preds
        finally:
            self._plugin_context = None

    def forward(self, raw_video: torch.Tensor, *, packed_nch: int):
        return self.predict_from_raw(raw_video, packed_nch=packed_nch)

