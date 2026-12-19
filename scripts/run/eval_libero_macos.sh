#!/bin/bash
# One Apple Silicon LIBERO episode: local MPS server + local MuJoCo client.

set -eu
set -o pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
CKPT_PATH="$PROJECT_ROOT/checkpoints/g05-libero/model.pt"
SUITE="libero_goal"
TASK_ID=0
NUM_TRIALS=1
RESOLUTION=256
VIDEO_RESOLUTION=720
VIDEO_FPS=60
PORT=12345
OUTPUT_DIR="$PROJECT_ROOT/outputs/libero_macos_$(date +%Y%m%d_%H%M%S)"
LIVE_VIEW=false
LIVE_VIEW_FPS=20

usage() {
    echo "Usage: bash scripts/run/eval_libero_macos.sh [options]"
    echo "  --ckpt_path FILE  --suite NAME  --task_id N  --num_trials N"
    echo "  --resolution N    --video_resolution N  --video_fps N"
    echo "  --port N          --output_dir DIR"
    echo "  --live_view       --live_view_fps N"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --ckpt_path) CKPT_PATH=$2; shift 2 ;;
        --suite) SUITE=$2; shift 2 ;;
        --task_id) TASK_ID=$2; shift 2 ;;
        --num_trials) NUM_TRIALS=$2; shift 2 ;;
        --resolution) RESOLUTION=$2; shift 2 ;;
        --video_resolution) VIDEO_RESOLUTION=$2; shift 2 ;;
        --video_fps) VIDEO_FPS=$2; shift 2 ;;
        --port) PORT=$2; shift 2 ;;
        --output_dir) OUTPUT_DIR=$2; shift 2 ;;
        --live_view) LIVE_VIEW=true; shift ;;
        --live_view_fps) LIVE_VIEW_FPS=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

cd "$PROJECT_ROOT"
if [ ! -x .venv/bin/python ]; then
    echo "ERROR: run scripts/setup_macos_libero.sh first." >&2
    exit 1
fi
PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export LIBERO_CONFIG_PATH="$PROJECT_ROOT/experiments/libero"

"$PYTHON_BIN" scripts/macos_libero_preflight.py --ckpt_path "$CKPT_PATH"
if "$PYTHON_BIN" scripts/utils/check_port.py --host 127.0.0.1 --port "$PORT"; then
    echo "ERROR: 127.0.0.1:$PORT is already in use." >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
SERVER_LOG="$OUTPUT_DIR/server.log"
CLIENT_LOG="$OUTPUT_DIR/client.log"
SERVER_PID=""

cleanup() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "Starting MPS policy server; log: $SERVER_LOG"
"$PYTHON_BIN" scripts/serve_policy_batched.py \
    --ckpt_path "$CKPT_PATH" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --device mps \
    --precision fp16 \
    --action_steps 10 \
    --max_batch_size 1 \
    --max_wait_ms 0 \
    --request_timeout_ms 900000 \
    eval_embodiment=libero \
    model.model_arch.discrete_action=false \
    model.model_arch.continuous_action=true \
    model.model_arch.return_continuous_action=true \
    model.model_arch.ar.ce_weight=0.0 \
    model.model_arch.vlm.linear_attn_backend=torch \
    model.model_arch.action_expert.linear_attn_backend=torch \
    model.model_arch.attn_implementation=sdpa \
    model.use_torch_compile=false \
    >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

echo "Waiting for 127.0.0.1:$PORT (model loading may take several minutes)"
SERVER_READY=false
READY_ATTEMPT=0
while [ "$READY_ATTEMPT" -lt 1800 ]; do
    if "$PYTHON_BIN" scripts/utils/check_port.py --host 127.0.0.1 --port "$PORT"; then
        SERVER_READY=true
        break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: policy server exited; see $SERVER_LOG" >&2
        exit 1
    fi
    READY_ATTEMPT=$((READY_ATTEMPT + 1))
    sleep 1
done
if [ "$SERVER_READY" != "true" ]; then
    echo "ERROR: policy server was not ready after 30 minutes; see $SERVER_LOG" >&2
    exit 1
fi

echo "Running $SUITE task $TASK_ID, $NUM_TRIALS trial(s); log: $CLIENT_LOG"
echo "  model input: ${RESOLUTION}x${RESOLUTION} per camera"
echo "  recording: ${VIDEO_RESOLUTION}x${VIDEO_RESOLUTION} per camera at ${VIDEO_FPS} FPS"
if [ "$LIVE_VIEW" = "true" ]; then
    set -- --live_view --live_view_fps "$LIVE_VIEW_FPS"
else
    set --
fi
"$PYTHON_BIN" experiments/libero/eval_libero_parallel.py \
    --server_uri "ws://127.0.0.1:$PORT" \
    --task_suite_name "$SUITE" \
    --task_id "$TASK_ID" \
    --num_trials_per_task "$NUM_TRIALS" \
    --num_parallel 1 \
    --num_steps_wait 10 \
    --env_resolution "$VIDEO_RESOLUTION" \
    --model_resolution "$RESOLUTION" \
    --video_fps "$VIDEO_FPS" \
    --timeout_s 900 \
    --output_dir "$OUTPUT_DIR" \
    --save_videos \
    "$@" \
    >"$CLIENT_LOG" 2>&1

RESULT_JSON="$OUTPUT_DIR/${SUITE}_parallel_results.json"
if [ ! -s "$RESULT_JSON" ]; then
    echo "ERROR: client finished without a result file; see $CLIENT_LOG" >&2
    exit 1
fi
cp "$RESULT_JSON" "$OUTPUT_DIR/summary.json"
if ! find "$OUTPUT_DIR/videos" -type f -name '*.mp4' -size +0c -print -quit | grep -q .; then
    echo "ERROR: episode finished without a non-empty video." >&2
    exit 1
fi
if [ ! -s "$SERVER_LOG" ] || [ ! -s "$CLIENT_LOG" ]; then
    echo "ERROR: expected non-empty server.log and client.log." >&2
    exit 1
fi

echo "Closed-loop episode complete: $OUTPUT_DIR"
echo "  server.log  client.log  summary.json  videos/"
