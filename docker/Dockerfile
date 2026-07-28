# CUDA image for GPU evaluation of all four backbones, MARMamba included.
#
#   docker build -f docker/Dockerfile -t mareval:cuda .
#   docker run --gpus all --rm -it \
#       -v $PWD/checkpoints:/workspace/checkpoints:ro \
#       -v $PWD/data:/workspace/data:ro \
#       -v $PWD/results:/workspace/results \
#       mareval:cuda \
#       python scripts/evaluate_syn.py -m marmamba --data-root /workspace/data/SynDeepLesion
#
# The devel (not runtime) base image is required: mamba-ssm compiles CUDA
# kernels at install time and needs nvcc, which the runtime image omits.
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ARG PYTHON_VERSION=3.10
ARG TORCH_VERSION=2.3.0
ARG BUILD_MAMBA=true

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0+PTX" \
    MAX_JOBS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} python${PYTHON_VERSION}-dev python3-pip \
        build-essential git ca-certificates \
        libgl1 libglib2.0-0 \
    && ln -sf /usr/bin/python${PYTHON_VERSION} /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Dependency layers are copied before the source, so editing code rebuilds
# only the last layer and not the (very slow) mamba-ssm compile.
COPY requirements/ /workspace/requirements/

RUN pip install --upgrade pip \
    && pip install torch==${TORCH_VERSION} torchvision==0.18.0 \
        --index-url https://download.pytorch.org/whl/cu121

RUN pip install -r requirements/base.txt \
    && pip install timm>=1.0 einops>=0.8 lpips>=0.1.4 thop>=0.1.1 \
    && pip uninstall -y opencv-python \
    && pip install opencv-python-headless>=4.8

# mamba-ssm is optional: MARViT / MARformer / MARPVT do not need it. Skip the
# multi-minute CUDA compile with --build-arg BUILD_MAMBA=false.
# --no-build-isolation is mandatory: the build imports the torch installed above.
RUN if [ "${BUILD_MAMBA}" = "true" ]; then \
        pip install causal-conv1d>=1.4.0 --no-build-isolation && \
        pip install mamba-ssm==2.2.4 --no-build-isolation ; \
    else \
        echo "skipping mamba-ssm; MARMamba will not be runnable in this image" ; \
    fi

COPY . /workspace
RUN pip install -e . --no-deps

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python", "scripts/check_setup.py"]
