# Reference container for ROCm fine-tuning recipes.
#
# Build:
#   docker build -t rocm-finetune-base:6.2 -f shared/rocm-base.Dockerfile .
#
# Run (MI300X, single GPU):
#   docker run -it --rm \
#     --device=/dev/kfd --device=/dev/dri \
#     --group-add video --ipc=host --shm-size 32G \
#     -v "$PWD":/workspace -w /workspace \
#     rocm-finetune-base:6.2 bash

FROM rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.4.1

ENV DEBIAN_FRONTEND=noninteractive \
    PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
    HSA_FORCE_FINE_GRAIN_PCIE=1 \
    HF_HOME=/workspace/.cache/huggingface \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git tmux htop vim ca-certificates curl jq \
    && rm -rf /var/lib/apt/lists/*

# Pre-install the libraries every recipe needs
RUN pip install --upgrade pip && \
    pip install \
      transformers==4.46.0 \
      peft==0.13.0 \
      trl==0.11.0 \
      accelerate==1.0.0 \
      datasets==3.0.0 \
      pyyaml sentencepiece protobuf

WORKDIR /workspace
CMD ["/bin/bash"]
