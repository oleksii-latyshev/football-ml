import cv2
from ultralytics import YOLO
from pathlib import Path
import torch

INPUT_DIR = Path('input_videos')
OUTPUT_DIR = Path('outputs')
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_NAME = 'yolov8n.pt'  # small, fast model by default
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
_model = None  # global cache


def get_model():
    global _model
    if _model is None:
        _model = YOLO(MODEL_NAME)
        # Ultralytics auto-selects device via args, we'll still print for clarity
        print(f"Model loaded on device: {DEVICE}")
    return _model


def process_video(path: Path):
    model = get_model()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f'Cannot open video: {path}')
        return

    # Prepare output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = OUTPUT_DIR / f"{path.stem}_pred.mp4"
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
    results = model.predict(frame, device=DEVICE, verbose=False)
        annotated = results[0].plot()  # draw boxes
        writer.write(annotated)
        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"Processed {frame_idx} frames...")

    cap.release()
    writer.release()
    print(f"Saved: {out_path}")


def main():
    videos = sorted([p for p in INPUT_DIR.glob('*.mp4')])
    if not videos:
        print('No .mp4 videos found in input_videos/')
        return
    for v in videos:
        process_video(v)


if __name__ == '__main__':
    main()
