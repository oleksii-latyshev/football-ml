from pathlib import Path
from ultralytics import YOLO
import torch
import torch.nn as nn  # noqa: F401 (for potential future extensions)

# PyTorch >=2.6 sets weights_only=True by default causing Ultralytics <patched> versions
# to fail unpickling full model objects. We trust official Ultralytics weights, so we
# monkeypatch torch.load to force weights_only=False when not explicitly provided.
_orig_torch_load = torch.load

def _torch_load_force_full(file, *args, **kwargs):  # pragma: no cover
    kwargs.setdefault('weights_only', False)
    return _orig_torch_load(file, *args, **kwargs)

torch.load = _torch_load_force_full  # type: ignore

VIDEO_PATH = Path('input_videos/08fd33_4.mp4')
MODEL_WEIGHTS = 'models/v1/weights/best.pt' 

if not VIDEO_PATH.exists():
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH.resolve()} — place your mp4 in input_videos/")

print(f"Loading model: {MODEL_WEIGHTS} ...")
model = YOLO(MODEL_WEIGHTS)

print(f"Running prediction on: {VIDEO_PATH}")
results = model.predict(str(VIDEO_PATH), save=True, show=False) 

first = results[0]
print(first)
print('================ BOXES ================')
for box in first.boxes:
    print(box)

print('\nOutputs saved next to the video (runs/detect/* by default).')