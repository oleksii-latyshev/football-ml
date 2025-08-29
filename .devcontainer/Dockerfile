FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTORCH_WEIGHTS_ONLY=False

RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget ca-certificates curl ffmpeg \
    libglib2.0-0 libgl1 libsm6 libxext6 libxrender-dev \
    build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspaces/football-ml

COPY requirements.txt ./requirements.txt

RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

COPY . .
