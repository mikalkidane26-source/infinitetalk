FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel AS build
ENV COMFYUI_DIR=/workspace/ComfyUI VENV_DIR=/workspace/venv \
    TORCH_CUDA_ARCH_LIST=12.0 CUDA_HOME=/usr/local/cuda MAX_JOBS=2
WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential ninja-build ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY scripts/setup-prod.sh /tmp/setup-prod.sh
RUN IT_ENV_ONLY=1 bash /tmp/setup-prod.sh \
    && /workspace/venv/bin/python -c 'import sageattention, hf_xet'

FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
ENV COMFYUI_DIR=/workspace/ComfyUI VENV_DIR=/workspace/venv PYTHONUNBUFFERED=1
WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates git ffmpeg aria2 wget curl libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /workspace /workspace
COPY scripts/ /workspace/scripts/
RUN /workspace/venv/bin/python -c 'import cv2, sageattention, hf_xet'
EXPOSE 8189
CMD ["bash", "/workspace/scripts/boot.sh"]
