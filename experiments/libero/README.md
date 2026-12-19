# LIBERO Evaluation

> Modified in GalaxeaVLA-AppleMac to document local evaluation on Apple Silicon.

This directory contains the client-side code for LIBERO simulation evaluation and the local LIBERO path configuration. The one-command evaluation entry point is `scripts/run/eval_libero.sh`, which lives outside this directory.

## Apple Silicon local closed loop

The macOS path is intentionally limited to local LIBERO simulation plus local MPS
inference. It does not install the CUDA-only training, RoboTwin, SAPIEN, or fused
attention stack.

Install Git and uv. For a fresh checkout, start with this fork. The tested
[model bundle](https://huggingface.co/OpenGalaxea/G05/tree/e312be81e90c56a55bcb26b57429bd39a335b449)
comes from OpenGalaxea/G05 revision `e312be8`.

```bash
git clone https://github.com/Undefinedefity/GalaxeaVLA-AppleMac.git
cd GalaxeaVLA-AppleMac
```

Run the following commands from the repository root.

```bash
# Creates Python 3.10.16, syncs the Darwin lock, verifies MPS, and installs
# official LIBERO commit 8f1084e with --no-deps under third_party/LIBERO.
bash scripts/setup_macos_libero.sh

# The setup pauses when weights are absent and prints every official direct URL.
# After placing the files at the printed paths, rerun setup, then test MuJoCo alone.
LIBERO_CONFIG_PATH=$(pwd)/experiments/libero \
    .venv/bin/python experiments/libero/smoke_libero_macos.py

# Default acceptance: libero_goal task 0, one trial, one env, and 256x256 model inputs.
# Each camera is rendered natively at 720x720 for a combined 1440x720, 60 FPS MP4.
bash scripts/run/eval_libero_macos.sh

# Model input, native MuJoCo recording resolution, and encoded FPS are independent.
bash scripts/run/eval_libero_macos.sh \
    --resolution 256 \
    --video_resolution 720 \
    --video_fps 60 \
    --output_dir outputs/libero_hd
```

To reproduce the three independent LIBERO-Goal tasks (turn on the stove, open the
middle drawer, put the bowl on the stove), run the following from the repository
root after setup. Each task uses five initial states and its own output directory.

```bash
(
    set -e
    mkdir -p outputs
    out=$(mktemp -d outputs/libero_goal.XXXXXX)
    for task in 7 0 1; do
        bash scripts/run/eval_libero_macos.sh --suite libero_goal \
            --task_id "$task" --num_trials 5 --port 14357 \
            --output_dir "$out/goal_$task"
    done
    printf 'Results in %s\n' "$out"
)
```

The runner binds the unchanged WebSocket protocol to `127.0.0.1`, forces the
continuous flow-matching path and PyTorch SDPA/linear-attention backends, and keeps
the simulator in a separate process. A completed episode is the acceptance signal;
task success is recorded but is not required. Its timestamped output contains
`server.log`, `client.log`, `summary.json`, and a non-empty video under `videos/`.

This is native high-resolution capture rather than an upscaled 256-pixel image.
MuJoCo renders each camera at `--video_resolution`; the client separately area-resizes
those frames to `--resolution` for inference. LIBERO captures unique simulation/control
frames at 20 Hz. A 60 FPS export repeats each control frame about three times to preserve
simulation time. Playback omits time spent waiting for policy responses. The burned-in
overlay shows step, inference number, action-chunk progress, the latest WebSocket policy
round-trip latency, and its effective Hz. Episode-average latency and effective Hz are
also written to `summary.json`.

The policy server accepts `--device mps --precision fp16`. On MPS the model body is
FP16, the policy's numerical-sensitivity whitelist is restored to FP32, and no outer
MPS autocast is enabled. `PYTORCH_ENABLE_MPS_FALLBACK=1` permits individual missing
operators to fall back, but an unavailable or failed MPS device is never replaced by
whole-model CPU inference.

## Contents

| File | Purpose |
|------|---------|
| `eval_libero_parallel.py` | Single-suite evaluation client: parallel environment rollouts that call the policy server over WebSocket. |
| `libero_eval_utils.py` | LIBERO utilities: observation/action conversion, gripper command state machine, environment construction, and video saving. |
| `libero_vector_env.py` | `LiberoAsyncVectorEnv`, a multiprocessing parallel environment wrapper. |
| `smoke_libero_macos.py` | Model-free 20-step, dual-camera MuJoCo/offscreen smoke and preview video. |
| `config.yaml` | Local LIBERO resource paths. This file is gitignored and generated automatically on first run. |

## Prerequisites

1. **Install LIBERO** (needed only for evaluation rollouts — training does not need the simulator).
   The `libero` package is not in `pyproject.toml` and is not a submodule, so `uv sync` does not
   install it. Install it with `--no-deps` so its pinned `requirements.txt` does not downgrade this
   repo's locked environment (the required `robosuite` / `bddl` / `robomimic` / `mujoco` are already
   pinned here):

   ```bash
   git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
   uv pip install -e ../LIBERO --no-deps
   python -c "import libero; print('libero ok')"
   ```
2. **Path config `config.yaml`**: when the LIBERO package is imported for the first time without config, it asks for paths interactively. Background runs can fail with `EOFError`. This repository handles that as follows:
   - Set `LIBERO_CONFIG_PATH=$(pwd)/experiments/libero` before evaluation, as shown in the command below.
   - `ensure_libero_config()` in `libero_eval_utils.py` derives resource paths from the installed LIBERO package and generates `config.yaml` at evaluation startup, so manual creation is not required.
   - The file contains local absolute paths and is gitignored. Edit it manually only if your LIBERO resources are not in the default location.

## Checkpoint Layout

LIBERO evaluation should use a self-contained checkpoint bundle with only the
files required for evaluation:

```text
checkpoints/g05-libero/
├── model.pt
├── action_tokenizer.pt
├── dataset_stats.json
├── .hydra/
│   └── config.yaml
└── hf_processor/
    ├── config.json
    ├── configuration.json
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── preprocessor_config.json
    ├── video_preprocessor_config.json
    ├── vocab.json
    └── merges.txt
```

Requirements:

- `.hydra/config.yaml` must be resolvable by the current codebase and use public `g05.*` targets, not legacy private-package targets.
- `.hydra/config.yaml` must not reference data YAML files that are absent from the current repository.
- `model.model_arch.hf_processor_path` and `model.processor.tokenizer_params.pretrained_model_name_or_path` must point to the bundled `hf_processor/`.
- `model.tokenizer.vq_config.ckpt_dir` and `model.model_arch.AT_CONFIG.ckpt_dir` must point to the bundled `action_tokenizer.pt`.
- `dataset_stats.json` must live at the bundle root; the policy server reads it from the checkpoint run directory.

## One-Command Batch Evaluation

```bash
bash scripts/run/eval_libero.sh <ckpt_path> [options] [key=value ...]

# Example
LIBERO_CONFIG_PATH=$(pwd)/experiments/libero \
CUDA_VISIBLE_DEVICES=0 \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
uv run bash scripts/run/eval_libero.sh \
    checkpoints/g05-libero/model.pt \
    --suites "libero_goal" \
    --num_trials 1 \
    --num_parallel 1
```

The script starts one batched policy server and one parallel client per suite, then summarizes all results automatically:

```mermaid
graph LR
    S["serve_policy_batched.py<br/>(dynamic batching, 1 GPU)"]
    C1["client: libero_goal"] -->|WebSocket| S
    C2["client: libero_spatial"] -->|WebSocket| S
    C3["client: libero_object"] -->|WebSocket| S
    C4["client: libero_10"] -->|WebSocket| S
    C1 & C2 & C3 & C4 --> J["summary.json<br/>(per-task + per-suite + overall)"]
```

Common options, with the full list documented in the script header:

| Option | Default | Description |
|--------|---------|-------------|
| `--output_dir` | `outputs/libero_eval_<ckpt-name>` | Output root directory. |
| `--num_trials` | 50 | Number of trials per task. |
| `--num_parallel` | 10 | Number of parallel environments per client. |
| `--suites` | all 4 suites | Space-separated suite names. |
| `--ensemble` | off | Average overlapping action predictions before executing each 10-step window. |
| `--save_videos` | off | Save rollout videos. |
| `key=value` | - | Hydra override forwarded to the server. |

For training runs that do not contain `.hydra/config.yaml`, pass the original
task YAML explicitly. The server then loads `dataset_stats.json` and
`action_tokenizer.pt` from the checkpoint run directory:

```bash
bash scripts/run/eval_libero.sh runs/my_run/checkpoints/step_28000.pt \
    --task_config configs/task/libero_ar.yaml \
    --suites "libero_goal" \
    --num_trials 1 \
    --num_parallel 1
```

## Output Layout

```text
outputs/libero_eval_<name>/
├── server.log                          # policy server log
├── <suite>/
│   ├── client.log                      # client log
│   └── <suite>_parallel_results.json   # per-task results
└── summary.json                        # per-task / per-suite / overall success rates
```

## Run A Single Suite

```bash
# 1. Start the server.
uv run python scripts/serve_policy_batched.py --ckpt_path <ckpt> --port 12345 eval_embodiment=libero --action_steps 10

# 2. Run the client.
uv run python experiments/libero/eval_libero_parallel.py \
    --server_uri ws://127.0.0.1:12345 \
    --task_suite_name libero_goal \
    --num_trials_per_task 10 \
    --output_dir outputs/my_eval/libero_goal
```

The client also supports `--task_id` for a single task, `--seed`, `--env_resolution`
(native per-camera render), `--model_resolution` (pre-inference resize), and
`--video_fps`. See the argparse definitions at the end of `eval_libero_parallel.py`.

Maximum steps per episode are hardcoded in `get_max_steps()` in `libero_eval_utils.py`: spatial 220, object 280, goal 300, 10 520, and 90 400.

## Training

The LIBERO fine-tuning config is `configs/task/libero.yaml`, and the data entry point is `configs/data/libero.yaml`:

```bash
# Sanity check: parses config, loads the current checkpoint/tokenizer, and exits after dry-run startup.
bash scripts/run/finetune.sh 1 libero --dry-run --max_datasets 1 --overfit_batch 1

# Full training.
bash scripts/run/finetune.sh 8 libero
```
