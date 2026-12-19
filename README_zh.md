# 在 Apple Silicon 上运行 Galaxea G0.5

[English](README.md) · **简体中文** · [仿真演示](#仿真演示) · [快速开始](#快速开始) · [实测结果](#实测结果) · [Mac 适配](#mac-适配) · [技术报告](https://opengalaxea.github.io/G05/)

本分支基于 [OpenGalaxea/GalaxeaVLA](https://github.com/OpenGalaxea/GalaxeaVLA/tree/89f2322b4ad016e192437adc1a2c253b05bab246) 修改，让一台 Mac 同时运行 **G0.5 策略推理**和 **LIBERO 闭环仿真**。模型通过 PyTorch MPS 在本机推理，无需 CUDA、远程推理服务器或实体机械臂。

## 仿真演示

**60 秒 · 1080p · 简体中文字幕** · [仓库内的 MP4 原片（14.9 MB）](assets/videos/G05_Mac_Wide.mp4)

点击播放器的音量图标即可听到普通话解说。

https://github.com/user-attachments/assets/2dd7dfd9-5163-4ea2-a550-a52deed351a2

`00:06` Mac 配置 · `00:14` 模型输入 · `00:21` 拉抽屉 · `00:30` 放碗 · `00:38` 开炉灶 · `00:44` 评测结果

## 实测结果

**Apple M5 · 32 GB 统一内存 · macOS 26.6.2** · 2026 年 12 月 19 日

[Mac 评测脚本](https://github.com/Undefinedefity/GalaxeaVLA-AppleMac/blob/e3eadcf953317ed8c55ceb4e6b424f9358f1d6b8/scripts/run/eval_libero_macos.sh)使用官方 [`g05-libero` 权重](https://huggingface.co/OpenGalaxea/G05/tree/e312be81e90c56a55bcb26b57429bd39a335b449/g05-libero)直接推理，未做额外微调。每项取前 5 个初始状态，逐回合运行，由 LIBERO 判定成败。

| 任务 ID | LIBERO-Goal 任务 | 成功回合 | 策略请求数 | 平均往返耗时 |
| ---: | :--- | ---: | ---: | ---: |
| 0 | 拉开柜子中间的抽屉 | 5/5 | 63 | 757.6 ms |
| 1 | 把碗放到炉灶上 | 5/5 | 46 | 919.4 ms |
| 7 | 打开炉灶 | 5/5 | 39 | 732.4 ms |
| | **合计** | **15/15** | **148** | **801.3 ms** |

这组结果只覆盖**表中三项任务**，未评测完整基准或真机实时控制。

![三个 LIBERO-Goal 任务的场景和腕部相机回放。机械臂分别拉开中间抽屉、把碗放到炉灶上、转动旋钮开灶。](assets/libero-macos.webp)

每列展示一个独立任务的首回合。上排是场景相机，下排是腕部相机。回放按仿真时间播放，较早完成的任务停在最后一帧。

**为什么回放看起来更快？** 仿真每秒执行 20 步，每次请求最多提供 10 步动作，覆盖 0.5 秒仿真时间。单次请求平均往返耗时为 0.801 秒，包含各任务首次推理和本机 WebSocket 通信。仿真器会等模型返回动作，录像会跳过等待时间。

## 快速开始

请在 Apple Silicon Mac 的原生 arm64 终端中使用 Git 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。上面的硬件是实测配置，最低内存需求尚未验证。

### 1. 下载代码和模型

以下命令只下载本次复现所需的 [12 个文件](https://huggingface.co/OpenGalaxea/G05/tree/e312be81e90c56a55bcb26b57429bd39a335b449)，约 12 GB。请保留 `.hydra/config.yaml` 的隐藏目录结构。

```bash
git clone https://github.com/Undefinedefity/GalaxeaVLA-AppleMac.git
cd GalaxeaVLA-AppleMac

uvx --python 3.10.16 --from 'huggingface-hub==0.35.0' hf download OpenGalaxea/G05 \
    --revision e312be81e90c56a55bcb26b57429bd39a335b449 \
    --local-dir checkpoints \
    --include 'g05-libero/model.pt' 'g05-libero/.hydra/config.yaml' \
              'g05-libero/dataset_stats.json' 'action_tokenizer.pt' \
              'qwen3_5_2b_base_processor/*'
```

### 2. 安装环境，运行第一个任务

在仓库根目录执行。安装脚本会准备 Python 3.10.16 和 [LIBERO `8f1084e`](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)，检查 MPS 和模型文件。第二条命令启动本地策略服务和 MuJoCo，默认跑一次拉抽屉任务。首次加载模型可能需要几分钟。

```bash
bash scripts/setup_macos_libero.sh && \
bash scripts/run/eval_libero_macos.sh
```

想边跑边看，可以在第二条命令末尾加 `--live_view`。按 `q` 或 `Esc` 只关闭预览，评测和录像会继续。

### 3. 检查结果

终端最后会打印 `outputs/libero_macos_<时间戳>/`。**先打开 `summary.json`**，比较 `total_successes` 和 `total_episodes`。脚本正常退出表示评测流程完成，任务成败由这两个字段确认。`videos/` 下有双视角 MP4，`server.log` 记录模型加载和内存，`client.log` 记录仿真进度和请求耗时。

<details>
<summary><strong>复跑表中的 15 个回合</strong></summary>

下面按实测顺序依次启动三次评测，每项单独加载模型。每次执行都会新建目录，保留之前的结果。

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

每个 `goal_*` 目录都有一份 `summary.json`。计算总平均耗时时，将三份 `total_policy_round_trip_ms` 相加，再除以三份 `total_infer_calls` 之和。

</details>

<details>
<summary><strong>排查权重、渲染或端口问题</strong></summary>

- **安装停在第 5 步**　检查 `checkpoints/g05-libero/.hydra/config.yaml`、`checkpoints/action_tokenizer.pt` 和 `checkpoints/qwen3_5_2b_base_processor/`。补齐缺失文件后重新运行安装脚本，预检会自动创建软链接。
- **端口占用**　在评测命令末尾加 `--port 14357`，或选择其他空闲端口。
- **单独检查渲染**　安装后可用下方命令运行 20 步 MuJoCo 仿真。它不加载策略，预览文件名中的 `failure` 属于预期行为。终端显示 `LIBERO smoke passed` 即表示通过。

```bash
LIBERO_CONFIG_PATH="$PWD/experiments/libero" \
    .venv/bin/python experiments/libero/smoke_libero_macos.py
```

</details>

## Mac 适配

- [加载权重](src/g05/utils/checkpoint/checkpoint_utils.py)时，先在 `meta` 设备上构建模型，再通过内存映射读取权重。模型主体使用 FP16，数值敏感参数保留 FP32。
- [策略服务](scripts/run/eval_libero_macos.sh)在 MPS 上运行连续动作推理，使用 PyTorch SDPA 和纯 PyTorch 线性注意力。个别算子可以回退到 CPU，MPS 不可用时预检会停止。
- [仿真客户端](experiments/libero/eval_libero_parallel.py)将语言指令、两路图像和机器人状态送入模型。每执行最多 10 步就用新观测重新规划。相机各渲染 720 × 720，模型各接收 256 × 256，录像保留 1440 × 720 双视角。

实测软件版本为 PyTorch 2.7.1、Transformers 4.57.1、MuJoCo 3.3.2 和 robosuite 1.4.0。详见 [依赖锁文件](uv.lock)、[LIBERO 评测指南](experiments/libero/README_zh.md#apple-silicon-本地闭环)和[模型架构文档](docs/README_zh.md)。

## 上游项目与许可

G0.5 由 [OpenGalaxea](https://github.com/OpenGalaxea/GalaxeaVLA/tree/89f2322b4ad016e192437adc1a2c253b05bab246) 发布。模型介绍、Linux/CUDA、微调及真机部署见[上游中文文档](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/README_zh.md)。本分支在 Mac 上验证的范围为本地推理和 LIBERO 仿真。

<details>
<summary>G0.5 论文引用与上游致谢</summary>

引用 [G0.5 论文](https://arxiv.org/abs/2608.11739)时可使用以下 BibTeX。

```bibtex
@misc{liu2026g05autoregressivestreamrobot,
  title={G0.5: One Autoregressive Stream for Robot Reasoning and Action},
  author={Yicheng Liu and Zibin Dong and Baijun Ye and Tianyuan Yuan and Tao Jiang and Anqi Yang and Shicheng Cao and Haonan Liu and Yue Sun and Zihan Guo and Xiao Liu and Ke Dong and Changxun Pan and Chenru Wu and Tailai Cheng and Xiaoshu Ren and Xinlei Zhang and Jianning Cui and Zijie Zhao and Haoyu Zhang and Kaiming Xu and Haodong Yang and Bowen Zhang and Jiahui Niu and Shaoting Zhu and Shiduo Zhang and Hang Zhao},
  year={2026},
  eprint={2608.11739},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2608.11739}
}
```

本项目建立在开源社区既有工作的基础上。实现受到 [open-pi-zero](https://github.com/allenzren/open-pi-zero)、[OpenVLA](https://github.com/openvla/openvla)、[Octo](https://github.com/octo-models/octo)、[OpenPI](https://github.com/Physical-Intelligence/openpi) 和 [LeRobot](https://github.com/huggingface/lerobot) 的启发，实验使用了包括 [OXE](https://github.com/google-deepmind/open_x_embodiment)、[RDT](https://github.com/thu-ml/RoboticsDiffusionTransformer)、[BridgeV2](https://github.com/rail-berkeley/bridge_data_v2) 和 [DROID](https://github.com/droid-dataset/droid) 在内的数据集。我们衷心感谢这些项目的作者公开代码和数据。

</details>

G0.5 材料遵循 [G0.5 社区许可协议](LICENSE-G0.5)（非商业用途，有限专利授权）。请保留 [NOTICE](NOTICE) 和修改声明。另见[第三方声明](THIRD_PARTY_NOTICES.md)、[Qwen3.5 许可](LICENSE_QWEN3_5.txt)和[历史版本许可范围](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/README_zh.md#许可证)。
