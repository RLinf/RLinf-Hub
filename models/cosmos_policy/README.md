# Cosmos Policy for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This is a self-contained RLinf-Hub adapter for NVIDIA [Cosmos Policy](https://github.com/NVlabs/cosmos-policy) checkpoints. It supports inference only. The adapter calls NVIDIA's Cosmos Policy implementation directly, without copying model code or modifying RLinf. Training, actor replay, and PPO/GRPO log-probability calculation are not implemented; those paths raise `NotImplementedError`.

## Supported scope

- Supports standard LIBERO observations with `suite: libero`; the default evaluation task is LIBERO 10.
- Uses the `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` checkpoint and its matching statistics and T5 text cache.
- Accepts two camera views, an 8-dimensional robot state, and task instructions, then returns a CPU FP32 `[B, 16, 7]` action chunk.
- Registers the model with `RLINF_EXT_MODULE=cosmos_policy` and uses RLinf's Hugging Face rollout worker and existing evaluation entry point.
- Training, actor replay, log-probability calculation, and value prediction are not implemented; those calls raise `NotImplementedError`.

The current dependency configuration targets the following version set.

| Component | Version or commit |
|---|---|
| RLinf | `1ddb94fa27ea8447e83f6c11ceb2475ed8cc3c74` |
| Cosmos Policy upstream source | `18a2accadf4e7a3531e56754102af5a24d2316da` |
| Python | 3.11 |
| PyTorch / TorchVision / TorchAudio | 2.11.0 / 0.26.0 / 2.11.0 |
| CUDA | 12.8 |
| FlashAttention | 2.8.3 |
| Transformer Engine | 2.17.0 |

## Directory layout

```text
models/cosmos_policy/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── constraints.txt
├── uv.toml
├── configs/
│   ├── cosmos_policy.yaml
│   └── libero_10_cosmos_policy_eval.yaml
├── cosmos_policy/
│   ├── __init__.py
│   ├── adapter.py
│   └── observation.py
└── tests/
    ├── test_cosmos_policy.py
    └── ray_smoke.py
```

`adapter.py` implements RLinf's `BasePolicy` interface and owns the upstream model as `self.policy`. `observation.py` converts state representations, image orientation, and field names. `__init__.py` provides the registration function and Hydra callback, and extends the package search path so the Hub adapter can import submodules from the official `cosmos_policy` package.

## Installation

### 1. Prepare the RLinf LIBERO environment

Set the two paths to your actual checkouts, then create and activate the LIBERO environment from the RLinf repository.

```bash
export RLINF_PATH=/path/to/RLinf
export RLINF_HUB_PATH=/path/to/RLinf-Hub

cd "$RLINF_PATH"
bash requirements/install.sh embodied --env libero
source .venv/bin/activate
```

### 2. Install the Cosmos Policy dependencies

Return to the RLinf-Hub root, add both the RLinf source tree and the Hub module to `PYTHONPATH`, and install the project requirements.

```bash
cd "$RLINF_HUB_PATH"
export COSMOS_POLICY_HUB_DIR="$PWD/models/cosmos_policy"
export PYTHONPATH="$RLINF_PATH:$COSMOS_POLICY_HUB_DIR${PYTHONPATH:+:$PYTHONPATH}"

uv --config-file models/cosmos_policy/uv.toml pip install \
  -r models/cosmos_policy/requirements.txt
```

The dependencies are installed into the active RLinf virtual environment. `requirements.txt` installs the official Cosmos Policy package at a fixed commit and the additional runtime dependencies. `constraints.txt` constrains PyTorch, NumPy 1.x, and the protobuf range required by Ray.

`uv.toml` builds the FlashAttention and Transformer Engine PyTorch extensions against the PyTorch installed in the active environment and uses four parallel compilation jobs. Transformer Engine 2.17.0 declares a CUDA 13 core dependency for its PyTorch extension; this configuration selects the corresponding core for a CUDA 12 build.

Compilation requires the CUDA 12.8 toolkit, `nvcc`, and a C++ compiler. LIBERO simulation uses MuJoCo EGL, so the container must also be able to load the NVIDIA graphics driver libraries. Create the NVIDIA container with `--gpus all` and `NVIDIA_DRIVER_CAPABILITIES=all` so NVIDIA Container Toolkit mounts the host driver libraries.

## Prepare model assets

Three files from the same model release are used together for inference. See the [official checkpoint](https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B).

| File | Purpose |
|---|---|
| `Cosmos-Policy-LIBERO-Predict2-2B.pt` | Cosmos Policy model weights |
| `libero_dataset_statistics.json` | Proprio normalization and action denormalization statistics |
| `libero_t5_embeddings.pkl` | Precomputed T5 embeddings for LIBERO task instructions |

Download the assets into a local directory from an activated environment.

```bash
hf download nvidia/Cosmos-Policy-LIBERO-Predict2-2B
```

After downloading, set the local paths under `rollout.model` in the evaluation YAML. The official model configuration also loads components such as the video tokenizer through the upstream loader's Hugging Face cache.

## Register with RLinf

Export the extension module name in the current environment.

```bash
export RLINF_EXT_MODULE=cosmos_policy
```

`RLINF_EXT_MODULE` makes every Ray worker import the module and call `register()`. The evaluation YAML additionally configures a Hydra callback so the main process registers the model before entering RLinf's `validate_cfg()`.

```yaml
hydra:
  callbacks:
    register_cosmos_policy:
      _target_: cosmos_policy.RegisterCosmosPolicy
```

`register()` is idempotent. Running the registration command on its own only checks registration in that Python process; the evaluation main process performs registration through this callback.

## Configuration and execution

### Model configuration

`cosmos_policy.yaml` defines the model defaults, camera inputs, normalization options, and sampling arguments. The adapter parses the configuration into a `DictConfig` named `policy_config` and passes it to the official functions. See the [model configuration](configs/cosmos_policy.yaml).

| Option | Meaning |
|---|---|
| `model_path` | Local checkpoint path or Hugging Face repository ID; mapped to the upstream `ckpt_path` |
| `config_name` | Registered upstream experiment name; mapped to the upstream `config` |
| `config_file` | Upstream configuration module used by the loader |
| `suite` | Observation and sampling layout; currently supports `libero` |
| `dataset_stats_path` | Normalization statistics matching the checkpoint |
| `t5_text_embeddings_path` | Task-instruction text cache |
| `chunk_size` / `action_dim` | Number of actions and control dimensions per action, 16 / 7 by default |
| `num_action_chunks` | Number of actions RLinf executes per step, 16 by default |
| `num_denoising_steps_action` | Number of action-denoising steps, 5 by default |
| `seed` / `randomize_seed` | Random seed and randomize option for the official sampler |

`config_name: cosmos_predict2_2b_480p_libero__inference_only` is the registered upstream experiment name. `config_file: cosmos_policy/config/config.py` is the module path required by the upstream loader.

`seed`, `randomize_seed`, and `num_denoising_steps_action` are passed to the official sampler only when they are present in the configuration; omitted values use the function defaults. Camera and normalization options are provided explicitly in the model YAML and must match the checkpoint's input layout.

### LIBERO 10 evaluation configuration

The complete evaluation configuration composes RLinf's LIBERO environment with the Hub model fragment. See the [evaluation configuration](configs/libero_10_cosmos_policy_eval.yaml).

```yaml
defaults:
  - env/libero_10@env.eval
  - cosmos_policy@rollout.model
  - override hydra/job_logging: stdout
```

`env/libero_10` is loaded from RLinf's configuration search path. `cosmos_policy` is loaded from the Hub configuration directory and placed under `rollout.model`. Model fields in the evaluation file override the fragment defaults.

Set the actual asset paths in the evaluation YAML.

```yaml
rollout:
  model:
    suite: libero
    model_path: /path/to/Cosmos-Policy-LIBERO-Predict2-2B/Cosmos-Policy-LIBERO-Predict2-2B.pt
    dataset_stats_path: /path/to/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json
    t5_text_embeddings_path: /path/to/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl
```

The statistics JSON is a model normalization asset. LIBERO tasks and initial states come from the environment implementation and are used as inputs to inference evaluation.


### Start evaluation

After activating the environment and setting the repository paths, run the original bash evaluation script from the RLinf root.

```bash
source "$RLINF_PATH/.venv/bin/activate"
export COSMOS_POLICY_HUB_DIR="$RLINF_HUB_PATH/models/cosmos_policy"
export PYTHONPATH="$RLINF_PATH:$COSMOS_POLICY_HUB_DIR${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=cosmos_policy

cd "$RLINF_PATH"
bash evaluations/run_eval.sh \
  libero_10_cosmos_policy_eval \
  --config-path "$COSMOS_POLICY_HUB_DIR/configs"
```

## Inputs, normalization, and action output

The RLinf rollout worker passes observations to the adapter in the following format.

| RLinf input | Shape | Cosmos Policy input |
|---|---|---|
| `main_images` | `[B,H,W,3]` or `[B,3,H,W]` | `primary_image` |
| `wrist_images` | `[B,H,W,3]` or `[B,3,H,W]` | `wrist_image` |
| `states` | `[B,8]` | 9-dimensional `proprio` |
| `task_descriptions` | List of B strings | A single task instruction |

RLinf orders the state as position 3, axis-angle 3, and gripper joint positions 2. The adapter converts the axis-angle rotation to a quaternion and reorders the result as gripper 2, position 3, and quaternion xyzw 4.

The standard RLinf LIBERO environment rotates camera images by 180 degrees. The adapter uses `flip_images` to restore the orientation expected by the official model and converts the images to contiguous HWC `uint8` NumPy arrays. Floating-point images are scaled from `[0,1]` when their maximum value does not exceed 1; other floating-point images are treated as `[0,255]`.

The official sampler performs JPEG compression, resizing, the center crop corresponding to training augmentation, proprio normalization, and action denormalization. The model output is converted directly to contiguous CPU FP32 `[B,16,7]` actions, with shape and finite-value checks.

Each rollout worker calls the official sampler per environment in observation order. RLinf executes the action chunks and collects the next batch of observations.

## Verification

### Offline CPU tests

Run the interface tests from the RLinf-Hub root.

```bash
source "$RLINF_PATH/.venv/bin/activate"
cd "$RLINF_HUB_PATH"
export PYTHONPATH="$RLINF_PATH:$PWD/models/cosmos_policy${PYTHONPATH:+:$PYTHONPATH}"

python -m pytest -q models/cosmos_policy/tests/test_cosmos_policy.py
```

The tests cover registration and configuration composition, upstream argument forwarding, observation conversion, action validation, batch ordering, and model parameter management. Upstream weight loading and sampling are mocked, so the tests run on CPU.

### Ray real-weight inference test

Use the same environment and paths to run real model inference on two visible GPUs.

```bash
CUDA_VISIBLE_DEVICES=0,1 python models/cosmos_policy/tests/ray_smoke.py
```

The script registers the model through the extension loader in two independent Ray processes, reads the local assets configured in the evaluation YAML, and runs warmup and timed inference. Its output includes each worker's action shape, dtype, parameter count, latency, and peak GPU memory; successful completion prints `RAY_SMOKE_OK`.

### Single-task LIBERO parity

Keep the installation environment and the exports above active in the same Bash shell. Assign one NVIDIA GPU and set `CUDA_VISIBLE_DEVICES` to its numeric index, for example `export CUDA_VISIBLE_DEVICES=0` if GPU 0 is assigned to you. If the scheduler supplies UUIDs or multiple GPUs, use `nvidia-smi --query-gpu=index,uuid --format=csv` to find the numeric index of one GPU in your allocation. This recipe launches one rollout and one environment worker on that GPU.

This profile selects LIBERO Spatial task 0, reset state 0, and 10 settling steps. The first Python command resets the native and RLinf environments independently to the same fixed initial state. It compares their observations and first action chunks after settling, checks that RLinf passes that chunk of 7-D actions to LIBERO unchanged, and runs an upstream native episode. The second Python command runs one episode through RLinf’s standard evaluation entry point.

```bash
(
  set -e
  if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ ]]; then
    printf '%s\n' 'Set CUDA_VISIBLE_DEVICES to one assigned GPU index.' >&2
    exit 1
  fi
  export CUDA_VISIBLE_DEVICES
  cd "$RLINF_HUB_PATH"
  export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
  export RLINF_EXT_MODULE=cosmos_policy DETERMINISTIC=True
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  export RAY_ADDRESS=local RAY_TMPDIR=/tmp
  export COSMOS_LIBERO_CKPT="$PWD/outputs/Cosmos-Policy-LIBERO-Predict2-2B"
  export COSMOS_PARITY_OUTPUT="$PWD/outputs/cosmos-libero-parity"

  hf download nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
    --revision cb689ec0e3347c13667d70a78a3447388f5c3bb8 \
    --local-dir "$COSMOS_LIBERO_CKPT"

  python "$COSMOS_POLICY_HUB_DIR/tests/libero_parity.py" \
    "$COSMOS_LIBERO_CKPT" "$COSMOS_PARITY_OUTPUT"
  python "$RLINF_PATH/evaluations/eval_embodied_agent.py" \
    --config-path "$COSMOS_POLICY_HUB_DIR/configs" \
    --config-name libero_10_cosmos_policy_eval +parity=libero_spatial_task0
)
```

The parity report is written to `native-parity.json` in the output directory. With the official snapshot on one B200, both camera inputs to Cosmos Policy and the first `[1, 16, 7]` action chunk matched exactly after settling. The maximum absolute difference in proprioception was `8.48e-8`.

The native episode first succeeded at action 75. The RLinf run recorded `success_once=1.0` and `episode_len=80` after finishing the last 16-action chunk. RLinf reports episode reward as return per step up to first success. Dividing the logged return by that reward (`5.0 / 0.06666667`) therefore implies first success at step 75.

The check covers one task and reset. The local B200 validation used Python 3.10.21, PyTorch 2.7.0+cu128, LIBERO 0.1.1, MuJoCo 3.3.2 and RoboSuite 1.4.0 with the pinned RLinf and Cosmos Policy source.
