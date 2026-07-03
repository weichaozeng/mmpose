from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_MMPOSE_ROOT = Path(__file__).resolve().parent
if str(_MMPOSE_ROOT) not in sys.path:
    sys.path.insert(0, str(_MMPOSE_ROOT))

from spad_rtmdet.trainer import SpadRTMDetTrainer


def parse_args():
    ap = argparse.ArgumentParser(description="Train SPAD detector plugins on top of frozen RTMDet-nano-hand")
    ap.add_argument("--det-config", type=str, required=True)
    ap.add_argument("--det-ckpt", type=str, required=True)
    ap.add_argument("--train-json", type=str, required=True)
    ap.add_argument("--test-json", type=str, required=True)
    ap.add_argument("--project", type=str, default="Runs/spad_det")
    ap.add_argument("--name", type=str, default="debug")
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--lr0", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--frame-rate", type=int, default=25)
    ap.add_argument("--eval-bbox-thr", type=float, default=0.3)

    ap.add_argument("--preprocessor", type=str, default="ppb", choices=["sum", "ppb", "stea"])
    ap.add_argument("--spad-output-frames", type=int, default=10)
    ap.add_argument("--spad-stride-frames", type=int, default=64)
    ap.add_argument("--spad-bins-per-gt", type=int, default=64)
    ap.add_argument("--spad-subsampling", type=int, default=320)
    ap.add_argument("--spad-packed-ch-order", type=str, default="RGB", choices=["RGB", "BGR"])
    ap.add_argument("--spad-bin-rate-hz", type=float, default=8000.0)

    ap.add_argument("--ppb-bocpd-gamma", type=float, default=5e-4)
    ap.add_argument("--ppb-quantile", type=float, default=1.0)
    ap.add_argument("--ppb-normalize", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ppb-min-filter-size", type=int, default=7)
    ap.add_argument("--stea-fast-window", type=int, default=16)
    ap.add_argument("--stea-slow-window", type=int, default=128)
    ap.add_argument("--stea-temporal-window", type=int, default=5)
    ap.add_argument("--stea-fast-tau", type=float, default=6.0)
    ap.add_argument("--stea-motion-sharpness", type=float, default=60.0)
    ap.add_argument("--stea-motion-threshold", type=float, default=0.05)
    ap.add_argument("--stea-stable-prior", type=float, default=16.0)
    ap.add_argument("--stea-normalize", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--stea-quantile", type=float, default=1.0)

    ap.add_argument("--plugin", type=str, default="temporal_ssd", choices=["none", "temporal_ssd", "spatial_only", "spatial_temporal"])
    ap.add_argument("--temporal-core", type=str, default="ssd", choices=["ssd"])
    ap.add_argument("--ssd-state-dim", type=int, default=8)
    ap.add_argument("--ssd-head-dim", type=int, default=16)
    ap.add_argument("--spatial-reduce-ratio", type=int, default=2)
    ap.add_argument("--spatial-kernel-size", type=int, default=3)
    ap.add_argument("--plugin-alpha-init", type=float, default=0.0)
    ap.add_argument("--freeze-detector", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    if args.preprocessor == "sum":
        args.preprocessor_kwargs = {"subsampling": int(args.spad_subsampling)}
    elif args.preprocessor == "ppb":
        args.preprocessor_kwargs = {
            "subsampling": int(args.spad_subsampling),
            "bocpd_gamma": float(args.ppb_bocpd_gamma),
            "normalize": bool(args.ppb_normalize),
            "quantile": float(args.ppb_quantile),
            "min_filter_size": int(args.ppb_min_filter_size),
        }
    else:
        args.preprocessor_kwargs = {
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

    if args.plugin == "none":
        ap.error("--plugin none leaves no trainable parameters; use test_det.py for the no-plugin baseline.")
    if args.ppb_min_filter_size % 2 == 0:
        ap.error(f"--ppb-min-filter-size must be odd, got {args.ppb_min_filter_size}")
    if args.spatial_kernel_size % 2 == 0:
        ap.error(f"--spatial-kernel-size must be odd, got {args.spatial_kernel_size}")
    if float(args.spad_bin_rate_hz) <= 0:
        ap.error(f"--spad-bin-rate-hz must be positive, got {args.spad_bin_rate_hz}")
    return args


def main():
    args = parse_args()
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if str(_MMPOSE_ROOT) not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([str(_MMPOSE_ROOT), *parts]) if parts else str(_MMPOSE_ROOT)
    trainer = SpadRTMDetTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()
