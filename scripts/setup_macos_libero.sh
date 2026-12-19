#!/bin/bash
# Install the locked Apple Silicon environment and pinned upstream LIBERO checkout.

set -eu
set -o pipefail

LIBERO_COMMIT="8f1084e3132a39270c3a13ebe37270a43ece2a01"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
LIBERO_DIR="$PROJECT_ROOT/third_party/LIBERO"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
    echo "ERROR: this setup targets Darwin arm64." >&2
    exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

cd "$PROJECT_ROOT"
export LIBERO_CONFIG_PATH="$PROJECT_ROOT/experiments/libero"
echo "macOS $(sw_vers -productVersion), $(uname -m)"
echo "[1/5] Installing CPython 3.10.16 and the locked project environment"
uv python install 3.10.16
uv sync --extra dev

echo "[2/5] Verifying native PyTorch MPS"
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -c 'import torch; assert torch.backends.mps.is_available(); x=torch.ones(4, device="mps", dtype=torch.float16); assert float(x.sum().cpu()) == 4.0; torch.mps.synchronize(); print(torch.__version__)'

echo "[3/5] Preparing official LIBERO at $LIBERO_COMMIT"
if [ ! -e "$LIBERO_DIR" ]; then
    mkdir -p "$PROJECT_ROOT/third_party"
    git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_DIR"
    git -C "$LIBERO_DIR" checkout --detach "$LIBERO_COMMIT"
elif [ ! -d "$LIBERO_DIR/.git" ]; then
    echo "ERROR: $LIBERO_DIR exists but is not a Git checkout; left unchanged." >&2
    exit 1
fi

CURRENT_COMMIT=$(git -C "$LIBERO_DIR" rev-parse HEAD)
if [ "$CURRENT_COMMIT" != "$LIBERO_COMMIT" ]; then
    echo "ERROR: existing LIBERO checkout is $CURRENT_COMMIT, expected $LIBERO_COMMIT." >&2
    echo "Move it aside or explicitly check out the pinned commit, then rerun." >&2
    exit 1
fi

echo "[4/5] Installing LIBERO without allowing its legacy dependencies to replace uv.lock"
uv pip install --python .venv/bin/python --no-deps -e "$LIBERO_DIR"
LIBERO_CONFIG_PATH="$LIBERO_CONFIG_PATH" .venv/bin/python -c \
    'from experiments.libero.libero_eval_utils import ensure_libero_import; print(ensure_libero_import())'

echo "[5/5] Checking the manually downloaded official G0.5 bundle"
if ! PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/macos_libero_preflight.py \
    --ckpt_path checkpoints/g05-libero/model.pt; then
    echo ""
    echo "Environment and LIBERO are ready. Download the listed files with your external"
    echo "downloader, preserve their relative paths, then rerun this setup script."
    exit 2
fi

echo "Setup complete. Run the simulator smoke before starting the full episode:"
echo "  .venv/bin/python experiments/libero/smoke_libero_macos.py"
