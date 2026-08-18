#!/usr/bin/env bash
# Fresh GPU pod -> experiment-ready. Idempotent; safe to re-run.
set -euo pipefail

echo "== GPU check =="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || {
  echo "No NVIDIA GPU visible; aborting." >&2
  exit 1
}

echo "== uv =="
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

echo "== Python env =="
uv sync

echo "== Sanity =="
uv run python -c "import torch; print(f'torch {torch.__version__}, cuda {torch.version.cuda}, device {torch.cuda.get_device_name(0)}')"

echo "Ready."
