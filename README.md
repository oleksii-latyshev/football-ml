# Football ML YOLOv8 Dev Container

This project sets up a reproducible development environment for experimenting with YOLOv8 on football videos.

## Features

- CUDA-enabled PyTorch base image (`pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime`)
- YOLOv8 (Ultralytics) + OpenCV
- Automatic GPU detection (falls back to CPU if no GPU)
- VS Code extensions (Python, Pylance, Jupyter, Black)
- Automatic dependency install and CUDA availability printout

## Getting Started

1. Install Docker and VS Code with the Dev Containers extension.
2. Open this folder in VS Code.
3. When prompted, _Reopen in Container_ (or use the Command Palette: _Dev Containers: Reopen in Container_).
4. Wait for dependencies to finish installing.
5. Place your input videos (`.mp4`) in `input_videos/` (already in repo but ignored by git).
6. Run the sample script:

```bash
python app.py
```

Outputs with YOLO annotations will be saved to `outputs/`.

## Customizing

- Change the model in `app.py` via `MODEL_NAME` (e.g. `yolov8s.pt`, `yolov8m.pt`). The weights are auto-downloaded and cached inside the container.
- Add more dependencies in `requirements.txt` and rebuild the container (Command Palette: _Dev Containers: Rebuild Container_).

## GPU Notes

The dev container is already configured for GPU (`--gpus=all`). Make sure on the host:

1. You have an NVIDIA GPU with recent drivers installed.
2. NVIDIA Container Toolkit is installed: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
3. Docker Desktop (Windows) is configured to enable GPU support (Settings > Resources > GPU). For WSL2 ensure the distro has CUDA support.

Inside the container you can verify:

```python
import torch; print('CUDA?', torch.cuda.is_available()); print('Device count:', torch.cuda.device_count())
```

If `False`, check driver/toolkit installation and restart Docker.

## License

Personal / educational use example.
