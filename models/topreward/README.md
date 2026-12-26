# TOPReward Frozen-VLM Reward for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

A world-model reward that never trains: a frozen Qwen3-VL sees the frames Wan generated together with a sentence asserting the task was completed, and the reward is whether `exp(log P(" True"))` clears a threshold, following [TOPReward](https://github.com/huggingface/lerobot/tree/main/src/lerobot/rewards/topreward). It replaces the per-suite `ResnetRewModel` in RLinf's Wan + OpenVLA-OFT + GRPO recipes for LIBERO; switching suites changes only the instruction text. Moved here from [RLinf#1554](https://github.com/RLinf/RLinf/pull/1554).

## Supported Scope

- **RLinf version:** `main` (`2596b45`) for the offline tests; the training readings below come from RLinf#1554 on an earlier commit.
- **Upstream:** [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), Wan checkpoints [RLinf-Wan-LIBERO-Spatial](https://huggingface.co/RLinf/RLinf-Wan-LIBERO-Spatial) and [RLinf-Wan-LIBERO-Object](https://huggingface.co/RLinf/RLinf-Wan-LIBERO-Object).
- **Capabilities:** a `wan_topreward` world-model backend (Wan generation unchanged, reward from the frozen VLM) and a reward-model config for RLinf's LIBERO-Spatial and LIBERO-Object GRPO recipes.
- **Limitations:** the 0/1 label drives `terminations` and the loss mask exactly as the ResNet's `round()` does; the probability itself is not exposed. Each env worker holds its own copy of the VLM weights.

## Directory Layout

```text
models/topreward/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── reward_model/
│       └── topreward.yaml # env.train.reward_model for RLinf's recipes
├── topreward/
│   ├── __init__.py        # register(): the wan_topreward backend
│   ├── backend.py         # WanBackend with the frozen-VLM reward model
│   └── reward_model.py    # TOPRewardModel
└── tests/
    └── test_topreward.py
```

## Install

Install RLinf with the Wan world model and OpenVLA-OFT, from an RLinf checkout, and activate the virtual environment the script creates there:

```bash
bash requirements/install.sh embodied --model openvla-oft --env wan
source .venv/bin/activate
```

Then, in the same shell and from the RLinf-Hub root, upgrade transformers in that environment for Qwen3-VL:

```bash
python -m pip install -r models/topreward/requirements.txt
```

Download the Wan checkpoint and the OpenVLA-OFT SFT checkpoint of the suite as in RLinf's [Wan example](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/wan.html), and [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) from Hugging Face:

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir /path/to/Qwen3-VL-8B-Instruct
```

## Usage

From the RLinf-Hub root, put the module and RLinf on `PYTHONPATH` so RLinf registers the backend in the driver and every Ray worker. RLinf's Docker images do not install the `rlinf` package, so `$RLINF_PATH` has to be on the path there too:

```bash
export RLINF_PATH=/path/to/RLinf
export PYTHONPATH="$PWD/models/topreward:$RLINF_PATH${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=topreward
export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
```

The launch runs RLinf's `wan_libero_<suite>_grpo_openvlaoft` recipe, switches the training env to `backend: wan_topreward`, and replaces `env.train.reward_model` with [`configs/reward_model/topreward.yaml`](configs/reward_model/topreward.yaml); everything else comes from the recipe. Set the policy and Wan checkpoint paths of the recipe plus `env.train.reward_model.from_pretrained`, then launch from the RLinf-Hub root (for LIBERO-Object, put `object` in place of `spatial` and `Object` in place of `Spatial`):

```bash
python "$EMBODIED_PATH/train_embodied_agent.py" \
    --config-path "$EMBODIED_PATH/config" \
    --config-name wan_libero_spatial_grpo_openvlaoft \
    "hydra.searchpath=[file://$PWD/models/topreward/configs]" \
    +reward_model@env.train.reward_model=topreward \
    env.train.backend=wan_topreward \
    runner.logger.experiment_name=wan_libero_spatial_topreward_grpo_openvlaoft \
    actor.model.model_path=/path/to/Openvla-oft-SFT-libero-spatial-traj1 \
    env.train.reward_model.from_pretrained=/path/to/Qwen3-VL-8B-Instruct \
    env.train.wan_wm_hf_ckpt_path=/path/to/RLinf-Wan-LIBERO-Spatial
```

`env.train.reward_model` keys:

| Key | Default | Meaning |
|---|---|---|
| `from_pretrained` | — | Qwen3-VL local directory or Hugging Face repo ID |
| `success_prob_threshold` | `0.46` | `exp(log P(" True"))` at or above this is a success |
| `window_frames` | `16` | frames per call, ending at the chunk boundary |
| `fps` | `2.0` | passed to the processor's `video_metadata`; it drives the temporal encoding |
| `dtype` | `bfloat16` | torch dtype name the VLM is loaded in |
| `attn_implementation` | `eager` | attention implementation passed to `from_pretrained` |

Two things to know before tuning:

- **Tune the window first.** Scores of one action chunk alone barely separate succeeding from failing episodes; a window that also covers the previous chunk separates them again, while moving the threshold changes little. The backend drops a slot's cached frames when the env restarts that slot, so a window always stays inside one episode.
- **The built-in prompt is a statement.** `TOPRewardModel` tells the VLM that the video completes the task instruction and reads the probability of `True`; the prompt is fixed in the code and has no config key. A question-style prompt scored an unrelated instruction higher than the correct one on the same frames.

## Verification and Results

Run the offline CPU tests from the RLinf-Hub root, with `RLINF_PATH` exported as in Usage (the VLM forward and diffsynth are stubbed):

```bash
PYTHONPATH="$PWD/models/topreward:$RLINF_PATH" pytest -q models/topreward/tests
```

They cover the threshold semantics, the per-slot frame window, the prompt and `video_metadata` handed to the processor, rejection of invalid settings, batches and reward-model configs, building the reward model from the env config, registration through `register()`, the backend dropping a restarted slot's frames, and composing RLinf's two recipes with the overrides of the launch command above. Result on RLinf `2596b45` in the `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` image (CPU, `openvla-oft` venv): `22 passed`.

Task-level results, from RLinf#1554 and not re-run for this move: `Wan + OpenVLA-OFT + GRPO`, 8 × AMD Instinct MI300X, 20 steps per arm, each arm paired with a ResNet arm that differs only in the reward model, scored on the real LIBERO simulator with all 500 episodes enumerated. The table reports success rate; one success rate has a standard error of 2.2 percentage points, and the difference of two, 3.1 percentage points.

| Suite | Base | ResNet classifier (best) | Frozen Qwen3-VL (best) |
|---|---|---|---|
| Spatial | `44.8%` | `57.4%` | `56.0%` |
| Object | `34.2%` | `36.8%` | `34.8%` |

Both gaps between the two scorers sit inside the 3.1-point standard error. The object row reuses the threshold and window calibrated on spatial. On object both scorers gain little over the base, so that row shows only that the scorer transfers across suites. Cost is one VLM forward per env slot per action chunk.
