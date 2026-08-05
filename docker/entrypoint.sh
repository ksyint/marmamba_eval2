#!/usr/bin/env bash
# Report the state of the container before running anything, so a missing
# mount surfaces immediately instead of forty minutes into an evaluation.
set -euo pipefail

echo "[entrypoint] mareval container"

if python -c "import torch" 2>/dev/null; then
  python - <<'PY'
import torch
print(f"[entrypoint] torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"[entrypoint]   cuda:{i} {torch.cuda.get_device_name(i)}")
else:
    print("[entrypoint]   no GPU visible -- did you pass --gpus all?")
PY
else
  echo "[entrypoint] torch is not installed (CPU image): models cannot be run"
fi

if python -c "import mamba_ssm" 2>/dev/null; then
  echo "[entrypoint] mamba_ssm present: MARMamba is runnable"
else
  echo "[entrypoint] mamba_ssm absent: MARViT / MARformer / MARPVT only"
fi

if [ -d /workspace/checkpoints ] && [ -n "$(ls -A /workspace/checkpoints 2>/dev/null)" ]; then
  echo "[entrypoint] checkpoints: $(ls /workspace/checkpoints | tr '\n' ' ')"
else
  echo "[entrypoint] warning: /workspace/checkpoints is empty."
  echo "[entrypoint]          mount it with -v \$PWD/checkpoints:/workspace/checkpoints:ro"
fi

if [ ! -d /workspace/data ]; then
  echo "[entrypoint] warning: /workspace/data is not mounted; evaluation will fail."
fi

mkdir -p /workspace/results
exec "$@"
