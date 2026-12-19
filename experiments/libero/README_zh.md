# LIBERO 评估

> 本文由 GalaxeaVLA-AppleMac 修改，补充 Apple Silicon 的本地仿真评测步骤。

本目录包含 LIBERO 仿真评测客户端和路径配置。Apple Silicon 使用 [macOS 评测脚本](../../scripts/run/eval_libero_macos.sh)，CUDA 环境使用 [Linux 评测脚本](../../scripts/run/eval_libero.sh)。

## Apple Silicon 本地闭环

macOS 路径仅覆盖本地 LIBERO 仿真与本地 MPS 推理，不安装 CUDA 专用训练、
RoboTwin、SAPIEN 或 fused-attention 栈。

请先按[快速开始](../../README_zh.md#快速开始)克隆本仓库，下载 OpenGalaxea/G05 版本 `e312be8` 的 12 个文件。以下命令在仓库根目录执行。如果安装停在第 5 步并提示缺少文件，请按提示补齐文件后重跑安装脚本。

### 安装和渲染检查

安装脚本会准备 Python 3.10.16，按 `uv.lock` 同步依赖，验证 MPS，再用 `--no-deps` 安装 `third_party/LIBERO` 中的指定版本 `8f1084e`。

```bash
bash scripts/setup_macos_libero.sh
```

如果想先单独检查渲染，可以运行下方命令。这一步不加载模型，预览文件名中会有 `failure`。终端显示 `LIBERO smoke passed` 即通过。

```bash
LIBERO_CONFIG_PATH="$PWD/experiments/libero" \
    .venv/bin/python experiments/libero/smoke_libero_macos.py
```

### 单回合评测

以下三种方式任选一种。默认运行 `libero_goal` 的任务 0，单环境、单回合。

```bash
bash scripts/run/eval_libero_macos.sh
```

如需查看模型收到的场景和腕部图像，开启实时预览。按 `q` 或 `Esc` 只关闭窗口，评测和录像会继续。

```bash
bash scripts/run/eval_libero_macos.sh --live_view
```

也可以分别设置模型输入分辨率、单路相机渲染分辨率和导出帧率。下面展示的是默认值。

```bash
bash scripts/run/eval_libero_macos.sh \
    --resolution 256 \
    --video_resolution 720 \
    --video_fps 60
```

### 复跑三个任务

下面按顺序运行 LIBERO-Goal 的开炉灶（7）、拉开中间抽屉（0）和把碗放到炉灶上（1）。每项独立评测前 5 个初始状态，分目录保存录像和结果。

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

### 日志、计时与录像

模型服务与仿真在两个进程中运行，通过绑定在 `127.0.0.1` 的 WebSocket 通信。模型使用连续流匹配、PyTorch SDPA 与纯 PyTorch 线性注意力。

默认输出目录为 `outputs/libero_macos_<时间戳>/`。如果指定了 `--output_dir`，结果写入指定目录。每个目录包含 `server.log`、`client.log`、`summary.json` 和 `videos/` 下的 MP4。评测正常结束时，查看 `summary.json` 中的 `total_successes` 和 `total_episodes` 判断成功回合数。

MuJoCo 按 `--video_resolution` 渲染两路图像，客户端将每路图像缩放到 `--resolution` 供模型使用。默认录像为 1440 × 720。仿真控制频率为 20 Hz，导出 60 FPS 时每个控制帧重复 3 次，按仿真时间播放，省去等待推理的时间。

视频顶部显示控制步、推理序号、动作段进度、最近一次策略请求的往返耗时和等效频率。`summary.json` 中的平均往返耗时按该任务全部回合的请求计算。

policy server 现在支持 `--device mps --precision fp16`。MPS 下模型主体为 FP16，
数值敏感白名单恢复为 FP32，且不启用外层 MPS autocast。
`PYTORCH_ENABLE_MPS_FALLBACK=1` 只允许单个不支持算子回退；MPS 不可用或整体失败时
不会静默切换成全 CPU 推理。

每次模型重算后，`server.log` 会记录 `device_memory`（MPS allocated/driver）和
`process_memory`（RSS/USS/peak RSS）。Apple Silicon 使用统一内存，因此这些值的
地址页可能重叠，不能简单相加。GPU 利用率可在运行期间从活动监视器的“窗口 → GPU
历史记录”查看，或另开终端运行：

```bash
sudo powermetrics --samplers gpu_power --show-process-gpu --sample-rate 1000
```

## 目录内容

| 文件 | 说明 |
|------|------|
| `eval_libero_parallel.py` | 单 suite 评估 client：并行 env rollout，通过 WebSocket 调用 policy server |
| `libero_eval_utils.py` | LIBERO 工具：obs/action 转换、gripper 命令状态机、env 构建、视频保存 |
| `libero_vector_env.py` | `LiberoAsyncVectorEnv`，多进程并行 env 封装 |
| `smoke_libero_macos.py` | 无模型的 20 步双相机 MuJoCo/offscreen smoke 与预览视频 |
| `config.yaml` | 本机 LIBERO 资源路径（**gitignored**，首次运行自动生成，见下） |

## 前置条件

macOS 的安装脚本已处理以下两步。Linux 用户可按以下说明手动安装。

1. **安装 LIBERO**。在仓库根目录执行以下命令，保留当前环境中已锁定的依赖版本。

   ```bash
   git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
   uv pip install -e ../LIBERO --no-deps
   ```
2. **路径配置 `config.yaml`**：LIBERO 包首次 import 时若找不到配置会交互式询问路径（后台运行会直接 `EOFError` 卡死）。本仓库的处理方式：
   - 评估前设置 `LIBERO_CONFIG_PATH=$(pwd)/experiments/libero`，见下方命令；
   - `libero_eval_utils.py` 的 `ensure_libero_config()` 在评估启动时自动从已安装的 LIBERO 包推导各资源路径并生成 `config.yaml`，无需手工创建；
   - 该文件含本机绝对路径，已 gitignore。如 LIBERO 资源放在非默认位置，可手工编辑此文件。

## Checkpoint 组织结构

macOS 用户请保留下载时的目录结构。[预检脚本](../../scripts/macos_libero_preflight.py)会在 `g05-libero/` 内创建 `action_tokenizer.pt` 和 `hf_processor/` 两个软链接，分别指向 `../action_tokenizer.pt` 和 `../qwen3_5_2b_base_processor/`，无需手动复制文件或修改配置。

LIBERO 评测推荐使用自包含 checkpoint bundle，并只保留评测必需文件：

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

要求：

- `.hydra/config.yaml` 必须是当前代码库可解析的配置，target 使用公开的 `g05.*`，不能保留旧的私有包 target。
- `.hydra/config.yaml` 不能引用当前仓库不存在的 data yaml。
- `model.model_arch.hf_processor_path` 和 `model.processor.tokenizer_params.pretrained_model_name_or_path` 指向 bundle 内的 `hf_processor/`。
- `model.tokenizer.vq_config.ckpt_dir` 和 `model.model_arch.AT_CONFIG.ckpt_dir` 指向 bundle 内的 `action_tokenizer.pt`。
- `dataset_stats.json` 放在 bundle 根目录，policy server 会从 checkpoint 的 run dir 读取它。

## 一键批量评估

```bash
bash scripts/run/eval_libero.sh <ckpt_path> [options] [key=value ...]

# 示例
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

脚本会启动 1 个 batched policy server + 每个 suite 1 个并行 client，全部跑完后自动汇总：

```mermaid
graph LR
    S["serve_policy_batched.py<br/>(动态 batching, 1 GPU)"]
    C1["client: libero_goal"] -->|WebSocket| S
    C2["client: libero_spatial"] -->|WebSocket| S
    C3["client: libero_object"] -->|WebSocket| S
    C4["client: libero_10"] -->|WebSocket| S
    C1 & C2 & C3 & C4 --> J["summary.json<br/>(per-task + per-suite + overall)"]
```

常用选项（完整列表见脚本头部注释）：

| 选项 | 默认 | 说明 |
|------|------|------|
| `--output_dir` | `outputs/libero_eval_<ckpt名>` | 输出根目录 |
| `--num_trials` | 50 | 每个 task 的 trial 数 |
| `--num_parallel` | 10 | 每个 client 的并行 env 数 |
| `--suites` | 4 个 suite 全跑 | 空格分隔的 suite 名 |
| `--save_videos` | 关 | 保存 rollout 视频 |
| `key=value` | — | 透传给 server 的 Hydra override |

## 输出布局

```
outputs/libero_eval_<name>/
├── server.log                          # policy server 日志
├── <suite>/
│   ├── client.log                      # client 日志
│   └── <suite>_parallel_results.json   # per-task 结果
└── summary.json                        # 汇总（per-task / per-suite / OVERALL 成功率）
```

## 单独跑某个 suite

```bash
# 1. 先起 server
uv run python scripts/serve_policy_batched.py --ckpt_path <ckpt> --port 12345 eval_embodiment=libero --action_steps 10

# 2. 再跑 client
uv run python experiments/libero/eval_libero_parallel.py \
    --server_uri ws://127.0.0.1:12345 \
    --task_suite_name libero_goal \
    --num_trials_per_task 10 \
    --output_dir outputs/my_eval/libero_goal
```

client 还支持 `--task_id`（只跑单个 task）、`--seed`、`--env_resolution`
（每路录像渲染）、`--model_resolution`（推理前缩放）和 `--video_fps` 等，见
`eval_libero_parallel.py` 末尾的 argparse 定义。

各 suite 的单 episode 最大步数硬编码在 `libero_eval_utils.py` 的 `get_max_steps()`：spatial 220 / object 280 / goal 300 / 10 520 / 90 400。

## 训练

LIBERO 微调 config 为 `configs/task/libero.yaml`，数据入口为 `configs/data/libero.yaml`：

```bash
# 快速 sanity check：解析配置、加载当前 checkpoint/tokenizer，dry-run 启动后退出。
bash scripts/run/finetune.sh 1 libero --dry-run --max_datasets 1 --overfit_batch 1

# 完整训练。
bash scripts/run/finetune.sh 8 libero
```
