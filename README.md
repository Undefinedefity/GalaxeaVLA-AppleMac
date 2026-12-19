# Galaxea G0.5 on Apple Silicon

**English** · [简体中文](README_zh.md) · [Demo](#simulation-demo) · [Quick start](#quick-start) · [Results](#results) · [Mac implementation](#mac-implementation) · [Project page](https://opengalaxea.github.io/G05/)

Run **G0.5 inference and closed-loop LIBERO simulation on one Mac**. This fork adapts [OpenGalaxea/GalaxeaVLA](https://github.com/OpenGalaxea/GalaxeaVLA/tree/89f2322b4ad016e192437adc1a2c253b05bab246) to PyTorch MPS. You can run the examples locally without CUDA, a remote policy server or a physical robot.

## Simulation demo

**60 seconds · 1080p · Simplified Chinese subtitles** · [Original MP4 in this repository (14.9 MB)](assets/videos/G05_Mac_Wide.mp4)

Unmute the player for Mandarin narration.

https://github.com/user-attachments/assets/2dd7dfd9-5163-4ea2-a550-a52deed351a2

`00:06` Mac setup · `00:14` Policy inputs · `00:21` Drawer · `00:30` Bowl · `00:38` Stove · `00:44` Results

## Results

**Apple M5 · 32 GB unified memory · macOS 26.6.2** · December 19, 2026

The [Mac runner](https://github.com/Undefinedefity/GalaxeaVLA-AppleMac/blob/e3eadcf953317ed8c55ceb4e6b424f9358f1d6b8/scripts/run/eval_libero_macos.sh) used the official [`g05-libero` checkpoint](https://huggingface.co/OpenGalaxea/G05/tree/e312be81e90c56a55bcb26b57429bd39a335b449/g05-libero) without further fine-tuning. It ran each task from the first five initial states, one episode at a time. LIBERO evaluated success.

| ID | LIBERO-Goal instruction | Successes | Policy calls | Mean round trip |
| ---: | :--- | ---: | ---: | ---: |
| 0 | Open the middle drawer of the cabinet | 5/5 | 63 | 757.6 ms |
| 1 | Put the bowl on the stove | 5/5 | 46 | 919.4 ms |
| 7 | Turn on the stove | 5/5 | 39 | 732.4 ms |
| | **Overall** | **15/15** | **148** | **801.3 ms** |

These results cover **three selected tasks**. Full-suite performance and real-time robot control remain untested.

![Scene and wrist views of three LIBERO-Goal rollouts. The robot opens a drawer, places a bowl on the stove and turns the stove knob.](assets/libero-macos.webp)

Each column shows the first episode of a separate task, with the scene camera above the wrist camera. Playback follows simulation time. Shorter episodes hold their final frame.

**Why does playback look faster?** Each call supplies up to 10 actions, covering 0.5 seconds at 20 simulation steps per second. A call took 0.801 seconds on average, including the first inference for each task and local WebSocket traffic. The simulator waits for the policy, and playback skips that wait.

## Quick start

Use a native arm64 terminal on an Apple Silicon Mac with Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). The M5 configuration above is a tested example. Minimum memory requirements have yet to be determined.

### 1. Get the code and weights

Download just the [12 files used for this run](https://huggingface.co/OpenGalaxea/G05/tree/e312be81e90c56a55bcb26b57429bd39a335b449) (about 12 GB). Keep the hidden `.hydra` directory in place.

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

### 2. Set up the environment and run one episode

Run both commands from the repository root. Setup installs Python 3.10.16 and [LIBERO `8f1084e`](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01), then checks the local environment and model files. The runner starts the MPS server and MuJoCo client for one drawer-opening episode. Model loading can take a few minutes.

```bash
bash scripts/setup_macos_libero.sh && \
bash scripts/run/eval_libero_macos.sh
```

Append `--live_view` to the second command to watch both cameras. Press `q` or `Esc` to close the preview while evaluation and recording continue.

### 3. Check the outcome

The runner prints a directory under `outputs/libero_macos_<timestamp>/`. **Open `summary.json` first.** A clean exit means the evaluation finished. Compare `total_successes` with `total_episodes` to see how many attempts succeeded. Find the dual-camera MP4 in `videos/`, model loading and memory usage in `server.log`, and rollout progress and request timings in `client.log`.

<details>
<summary><strong>Reproduce all 15 episodes in the table</strong></summary>

This loop runs the tasks in the original order, starting a fresh server for each. It creates a new output directory each time you run it.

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

Each `goal_*` folder contains a `summary.json`. To compute the overall mean, divide the sum of `total_policy_round_trip_ms` across all three files by the sum of `total_infer_calls`.

</details>

<details>
<summary><strong>Troubleshoot model files, rendering or ports</strong></summary>

- **Setup stops at step 5.** Check `checkpoints/g05-libero/.hydra/config.yaml`, `checkpoints/action_tokenizer.pt` and `checkpoints/qwen3_5_2b_base_processor/`. Restore missing files and rerun setup. Preflight creates the symlinks.
- **Port in use.** Append `--port 14357` to the evaluation command or choose another free port.
- **Test rendering in isolation.** After setup, run the 20-step MuJoCo check below. It skips the policy, so `failure` in the preview filename is expected. Look for `LIBERO smoke passed` in the terminal.

```bash
LIBERO_CONFIG_PATH="$PWD/experiments/libero" \
    .venv/bin/python experiments/libero/smoke_libero_macos.py
```

</details>

## Mac implementation

- [Checkpoint loading](src/g05/utils/checkpoint/checkpoint_utils.py) initializes the model on the `meta` device and memory-maps the weights. Most parameters use FP16, with sensitive parameters kept in FP32.
- The [MPS runner](scripts/run/eval_libero_macos.sh) uses continuous actions, PyTorch SDPA and native PyTorch linear attention. Individual operators can fall back to CPU. Preflight stops if MPS is unavailable.
- The [simulator client](experiments/libero/eval_libero_parallel.py) sends the instruction, both camera views and robot state to the policy. It requests a new plan after at most 10 steps. Each camera renders at 720 × 720, the model receives 256 × 256 per view and the recording keeps both views at 1440 × 720 combined.

Tested with PyTorch 2.7.1, Transformers 4.57.1, MuJoCo 3.3.2 and robosuite 1.4.0. See the [lockfile](uv.lock), [LIBERO evaluation guide](experiments/libero/README.md#apple-silicon-local-closed-loop) and [architecture docs](docs/README.md).

## Upstream and licensing

[OpenGalaxea](https://github.com/OpenGalaxea/GalaxeaVLA/tree/89f2322b4ad016e192437adc1a2c253b05bab246) released G0.5. The [upstream README](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/README.md) covers the model, Linux/CUDA setup, training and real-robot deployment. Mac validation in this fork covers local inference and LIBERO simulation.

<details>
<summary>Cite G0.5 and view upstream acknowledgements</summary>

Use this BibTeX entry for the [G0.5 paper](https://arxiv.org/abs/2608.11739).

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

This project builds upon prior work from the open source community. The implementation was inspired by [open-pi-zero](https://github.com/allenzren/open-pi-zero), [OpenVLA](https://github.com/openvla/openvla), [Octo](https://github.com/octo-models/octo), [OpenPI](https://github.com/Physical-Intelligence/openpi), and [LeRobot](https://github.com/huggingface/lerobot), and the experiments make use of datasets including [OXE](https://github.com/google-deepmind/open_x_embodiment), [RDT](https://github.com/thu-ml/RoboticsDiffusionTransformer), [BridgeV2](https://github.com/rail-berkeley/bridge_data_v2), and [DROID](https://github.com/droid-dataset/droid). We sincerely thank the authors of these projects for making their code and data publicly available.

</details>

G0.5 materials are licensed under the [G0.5 Community License](LICENSE-G0.5) (non-commercial use, limited patent license). Retain the [NOTICE](NOTICE) and modification notices. See also the [third-party notices](THIRD_PARTY_NOTICES.md), [Qwen3.5 license](LICENSE_QWEN3_5.txt) and [historical licensing boundaries](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/README.md#license).
