# LIBERO 评估

> 本文由 GalaxeaVLA-AppleMac 修改，补充 Apple Silicon 的本地仿真评测步骤。

本目录包含 LIBERO 仿真评估的 client 端代码与本机 LIBERO 路径配置。一键评估入口在 `scripts/run/eval_libero.sh`（不在本目录）。

## Apple Silicon 本地闭环

macOS 路径仅覆盖本地 LIBERO 仿真与本地 MPS 推理，不安装 CUDA 专用训练、
RoboTwin、SAPIEN 或 fused-attention 栈。

请先安装 Git 和 uv。首次下载请使用下方仓库，实测使用的[权重与处理器](https://huggingface.co/OpenGalaxea/G05/tree/e312be81e90c56a55bcb26b57429bd39a335b449)来自 OpenGalaxea/G05 的 `e312be8` 版本。

```bash
git clone https://github.com/Undefinedefity/GalaxeaVLA-AppleMac.git
cd GalaxeaVLA-AppleMac
```

以下命令在仓库根目录执行。

```bash
# 创建 Python 3.10.16、同步 Darwin 锁文件、验证 MPS，并以 --no-deps
# 把官方 LIBERO 8f1084e 安装到 third_party/LIBERO。
bash scripts/setup_macos_libero.sh

# 缺少权重时 setup 会暂停并打印每个官方直链。按输出路径放好文件、
# 重新运行 setup 后，先单独验证 MuJoCo。
LIBERO_CONFIG_PATH=$(pwd)/experiments/libero \
    .venv/bin/python experiments/libero/smoke_libero_macos.py

# 默认验收：libero_goal、task 0、1 个 trial、1 个 env；模型双相机输入 256x256。
# 录像默认每路相机真实渲染 720x720，合成 1440x720、60 FPS MP4。
bash scripts/run/eval_libero_macos.sh

# 实时查看模型实际收到的 agentview 与腕部相机画面。
# q 或 Esc 只关闭窗口，episode 会继续执行并保存视频。
bash scripts/run/eval_libero_macos.sh --live_view

# 可单独调整模型输入、MuJoCo 录像渲染分辨率和导出帧率。
bash scripts/run/eval_libero_macos.sh \
    --resolution 256 \
    --video_resolution 720 \
    --video_fps 60 \
    --output_dir outputs/libero_hd
```

完成安装和权重检查后，在仓库根目录运行以下命令，可依次复跑 LIBERO-Goal 的开炉灶（7）、拉开中间抽屉（0）和把碗放到炉灶上（1）。每项独立评测前 5 个初始状态，分目录保存录像和结果。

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

runner 使用现有 WebSocket 协议并只绑定 `127.0.0.1`，强制连续
flow-matching、PyTorch SDPA 与纯 PyTorch linear-attention；模型服务和仿真仍是
独立进程。完整跑完 episode 即通过，任务是否成功只记录。带时间戳的输出目录包含
`server.log`、`client.log`、`summary.json` 和 `videos/` 下的非空视频。

录像不是把 256 像素画面后期放大：MuJoCo 按 `--video_resolution` 为每路相机直接
渲染，client 再用 area resize 生成独立的 `--resolution` 模型输入。LIBERO 的
仿真/控制采样率为 20 Hz；`--video_fps 60` 会把每个真实控制帧沿时间轴重复约 3 次，
按仿真时间播放，省去等待推理的时间。视频顶部会烧录 step、推理序号、
action chunk 进度、最近一次 WebSocket 策略往返耗时及其等效 Hz；`summary.json` 同时
记录整集的平均策略往返耗时和等效频率。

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

1. **安装 LIBERO**：见仓库根 `README.md`「安装 Libero 仿真支持」一节（`cd ../LIBERO && uv pip install -e .`）。
2. **路径配置 `config.yaml`**：LIBERO 包首次 import 时若找不到配置会交互式询问路径（后台运行会直接 `EOFError` 卡死）。本仓库的处理方式：
   - 评估前设置 `LIBERO_CONFIG_PATH=$(pwd)/experiments/libero`，见下方命令；
   - `libero_eval_utils.py` 的 `ensure_libero_config()` 在评估启动时自动从已安装的 LIBERO 包推导各资源路径并生成 `config.yaml`，无需手工创建；
   - 该文件含本机绝对路径，已 gitignore。如 LIBERO 资源放在非默认位置，可手工编辑此文件。

## Checkpoint 组织结构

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
