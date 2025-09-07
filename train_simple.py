#!/usr/bin/env python
"""Minimal YOLO training script (PyTorch 2.6+ safe loading workaround).

Run simply:  python train_simple.py
Environment overrides optional: EPOCHS, BATCH, IMGSZ, DEVICE, WORKERS.
Falls back to disabling weights_only if safe allowlist still blocks loading.
"""
from __future__ import annotations
import os
import sys
import traceback

def prepare_safe_loading():
    """Allowlist required classes and monkey-patch torch.load to default weights_only=False."""
    try:
        import torch
        # Monkey-patch torch.load to force weights_only=False unless explicitly provided
        _orig_load = torch.load

        def _patched_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_load(*args, **kwargs)

        torch.load = _patched_load  # type: ignore

        try:
            import ultralytics.nn.tasks as tasks
            torch.serialization.add_safe_globals([
                tasks.DetectionModel,
                torch.nn.Sequential,
            ])
        except Exception as e:  # pragma: no cover
            print(f"[warn] Partial allowlist failed: {e}")
    except Exception as e:  # pragma: no cover
        print(f"[warn] prepare_safe_loading error: {e}")

prepare_safe_loading()

from ultralytics import YOLO  # noqa: E402

MODEL = "yolov5xu.pt"
DATA = "dataset/data.yaml"
EPOCHS = 100
BATCH = 4
IMGSZ = 640
DEVICE = 0  # or "cpu"
WORKERS = 8

# Optional environment overrides
EPOCHS = int(os.getenv("EPOCHS", EPOCHS))
BATCH = int(os.getenv("BATCH", BATCH))
IMGSZ = int(os.getenv("IMGSZ", IMGSZ))
DEVICE = os.getenv("DEVICE", str(DEVICE))
WORKERS = int(os.getenv("WORKERS", WORKERS))


def load_model(weights: str):
    """Load model; if safe mode blocks, retry with PYTORCH_WEIGHTS_ONLY=0."""
    os.environ.setdefault('PYTORCH_WEIGHTS_ONLY', '1')
    try:
        return YOLO(weights)
    except Exception as e:
        msg = f"{e}".lower()
        if 'unpicklingerror' in msg or 'weights only load failed' in msg:
            print('[info] Strict safe load blocked weights. Retrying with PYTORCH_WEIGHTS_ONLY=0')
            os.environ['PYTORCH_WEIGHTS_ONLY'] = '0'
            try:
                return YOLO(weights)
            except Exception as e2:
                print('[error] Second load attempt failed:')
                traceback.print_exception(e2)
                sys.exit(1)
        else:
            traceback.print_exception(e)
            sys.exit(1)


def main():
    print('[info] Params (override via env if needed):')
    print({'model': MODEL, 'data': DATA, 'epochs': EPOCHS, 'batch': BATCH, 'imgsz': IMGSZ, 'device': DEVICE, 'workers': WORKERS})

    model = load_model(MODEL)

    train_kwargs = dict(
        data=DATA,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMGSZ,
        device=DEVICE,
        workers=WORKERS,
    )
    print('[info] Training with:', train_kwargs)
    results = model.train(**train_kwargs)
    print('[info] Training finished.')
    return results


if __name__ == '__main__':
    main()
