# LingBot-VA for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

An inference-only RLinf-Hub adapter for the Robbyant [LingBot-VA](https://github.com/Robbyant/LingBot-VA) world action model on LIBERO. The adapter registers `model_type: lingbotva` through `RLINF_EXT_MODULE` and drives RLinf's `LiberoEnv` with the native chunked protocol: reset once per episode, generate an action chunk, execute it, feed the executed key frames and the full native action chunk into `kv_update`, then generate the next chunk.

## Supported scope

- Standard LIBERO through RLinf's `LiberoEnv`, one environment per process.
- Native LIBERO chunk layout: 7 action channels, 4 video frames per chunk and 4 controls per frame. The first chunk skips its predicted leading frame (12 controls); later chunks execute all 16 controls.
- Observation conversion from RLinf's 180-degree rotated camera tensors to LingBot-VA's vertically flipped images, plus raw robosuite per-step observations for the KV-cache replay.
- Registered as `model_type: lingbotva`. Training, SFT, PPO/GRPO logprobs and values are not implemented and raise `NotImplementedError`.
- Verified on Ascend 950DT (2 x 96 GB, one process per NPU). The `device_profile: ascend` overlays under `lingbot_va/ascend/` are optional device patches.

## Versions

| Component | Version or revision |
|---|---|
| RLinf | `0.5.0.dev0`, commit `3d303b1838cd96d3f41c66cc2f74711bdee8e5e8` |
| LingBot-VA upstream | `7c6ffa9` (`wan_va` package, unmodified model code) |
| Checkpoint | `robbyant/lingbot-va-posttrain-libero-long`, revision `0e89d1e753019988aba484e8da2dc0810e264d9f` |
| RLinf interpreter | Python 3.12, torch 2.13.0+cpu, torch_npu 2.13.0.post1+dev20261216, transformers 4.57.6, numpy 1.26.4, rlinf-libero 0.1.3, robosuite 1.4.1, mujoco 3.3.7 |
| Native worker interpreter | Python 3.12, torch 2.13.0+cpu, torch_npu 2.13.0.post1+dev20261216 (CANN 9.3), transformers 5.19.0, diffusers 0.42.1, numpy 2.3.5, easydict 1.15 |

## Why a separate worker process

The native LingBot-VA server needs Transformers 5.x (UMT5) and Diffusers 0.42.x, whose `huggingface_hub>=1.32` requirement conflicts with the `huggingface_hub<1.0` cap of the Transformers 4.x pin that an RLinf embodied environment installs. The adapter therefore runs two interpreters: RLinf and `LiberoEnv` stay in the RLinf environment, while `lingbot_va/native_worker.py` runs in the interpreter that owns the validated LingBot-VA stack. Requests are length-prefixed pickled dicts over pipes, the model stays loaded between chunks, and worker logs go to `<save_root>/native_worker.log`.

## Package layout

```text
models/lingbot_va/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   ├── lingbot_va.yaml            # model fragment for RLinf rollouts/evaluation
│   └── libero_10_eval.yaml        # fixed-sample LIBERO-10 evaluation config
├── lingbot_va/
│   ├── __init__.py                # RLINF_EXT_MODULE register()
│   ├── adapter.py                 # LingbotVAActionModel policy and action selection
│   ├── backend.py                 # subprocess client for the native worker
│   ├── native_worker.py           # runs in the native interpreter
│   ├── observation.py             # LIBERO observation conversion
│   ├── state.py                   # per-episode chunk state
│   └── ascend/                    # NPU overlays (optional device profile)
├── scripts/
│   └── eval_libero.py             # RLinf LiberoEnv evaluation entry
└── tests/
    └── test_lingbotva.py
```

## Install

### 1. RLinf LIBERO environment

Create RLinf's embodied LIBERO environment as described by RLinf and install the LIBERO assets: `rlinf-libero==0.1.3` ships without the `libero/libero/assets` directory, so provide them through RLinf's LIBERO setup step. Then expose this package:

```bash
export RLINF_HUB_PATH=/path/to/RLinf-Hub
export PYTHONPATH="$RLINF_HUB_PATH/models/lingbot_va${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=lingbot_va
```

`requirements.txt` installs nothing extra inside the RLinf interpreter.

### 2. LingBot-VA source and weights

Clone the upstream LingBot-VA repository at revision `7c6ffa9` and download the `robbyant/lingbot-va-posttrain-libero-long` checkpoint at revision `0e89d1e753019988aba484e8da2dc0810e264d9f`. Point `LINGBOT_VA_REPO_PATH` at the checkout (the directory containing `wan_va/`) and `LINGBOT_VA_MODEL_ROOT` at the weights directory.

### 3. Native worker interpreter

The worker interpreter is a second Python environment with the upstream LingBot-VA requirements and an accelerator stack that supports Transformers 5.x. On Ascend 950DT the verified combination is torch 2.13.0+cpu with torch_npu 2.13.0.post1+dev20261216 (CANN 9.3), transformers 5.19.0, diffusers 0.42.1, numpy 2.3.5 and easydict 1.15. Keep that combination out of the RLinf environment.

### 4. Environment variables

```bash
export LINGBOT_VA_MODEL_ROOT=/path/to/lingbot-va-posttrain-libero-long
export LINGBOT_VA_REPO_PATH=/path/to/lingbot-va
export LINGBOT_VA_PYTHON=/path/to/native-worker/python
```

`configs/lingbot_va.yaml` reads these variables for `model_path`, `lingbotva.repo_path`, `lingbotva.model_root` and `lingbotva.python_executable`. If `easydict` lives in a directory outside the worker interpreter's path (for example a `--target` install), pass `model.lingbotva.extra_site_paths=[/path/to/pylib]`.

## Register with RLinf

Export `RLINF_EXT_MODULE=lingbot_va` so every Ray worker and the evaluation entry import this package and call `register()`. The hook calls `rlinf.models.register_model("lingbotva", build_lingbotva, category="embodied")` and `SupportedModel.register("lingbotva")` and is idempotent. `register()` imports RLinf lazily, so the native worker can import `lingbot_va.ascend` without RLinf installed.

## Launch evaluation

`scripts/eval_libero.py` is the evaluation entry. It builds RLinf's `LiberoEnv` for a LIBERO task and initial state, builds the policy with `rlinf.models.get_model` and drives the chunk loop, handing the adapter every executed step's raw observation. A generic RLinf chunk worker forwards only the last wrapped observation of a chunk, which cannot advance LingBot-VA's KV cache.

```bash
cd "$RLINF_HUB_PATH/models/lingbot_va"
python scripts/eval_libero.py   eval.task_id=0 eval.init_state_index=0 eval.max_chunks=2   eval.output_dir=./runtime/lingbot_va/eval-idx0   model.lingbotva.extra_site_paths=[/path/to/easydict-site]
```

- `eval.max_chunks=null` (the default) runs the episode until success or `max_episode_steps`; `eval.max_chunks=2` replays the recorded two-chunk sample.
- `eval.episodes` (default 1) runs that many episodes back to back in one process, resetting the environment and the native server between them. Use `eval.episodes=2` to check the chunk-0 reset parity.
- `eval.init_state_index` selects the LIBERO initial state of the task. The entry converts it to LIBERO's global reset-state id.
- `configs/libero_10_eval.yaml` pins the fixed-sample protocol: LIBERO-10 task 0, seed 100, `reset_seed: 100`, `num_steps_wait: 5`, `reset_gripper_open: false`, 128 x 128 cameras, one in-process simulator and a 520-step horizon (RLinf's LIBERO-10 evaluation horizon).
- The run writes `report.json` into `eval.output_dir` with one block per episode (initial observation digests, native action chunk digests, executable control digests, first key-frame digests, KV update sizes, termination reason and timing), a `summary` block, worker versions and `worker_memory` (device allocated/reserved peaks from torch_npu plus worker VmHWM/VmRSS).

### Ascend device profile

`lingbotva.device_profile: ascend` installs the overlays in `lingbot_va/ascend/` before the native server is built: frozen-weight retention, constant-input memoization and NPU RoPE. The overlays originate from the Huawei vLLM-Omni LingBot-VA port for CANN 9.3 / torch_npu 2.13 and change no weights or diffusion math. Set `model.lingbotva.device_profile=none` to run the upstream code without the overlays on other accelerators.

## Verified results

Environment: Ascend 950DT, CANN 9.3, NPU 1 via `ASCEND_RT_VISIBLE_DEVICES=1`.

- Offline contract tests (`pytest -q models/lingbot_va/tests`): 15 passed. They cover registration, observation orientation, action selection order, chunk state transitions, rejection paths (including mis-shaped action chunks) and worker framing without loading weights.
- Fixed-sample evaluation through `scripts/eval_libero.py` on RLinf `LiberoEnv`, two chunks per initial state. The references are unmodified upstream `VA_Server.infer` calls with the same reset seed and the same per-step observations, recorded on the same host renderer:

| Case (LIBERO-10 task 0, seed 100) | Native chunk 0, (7,4,4) | Native chunk 1, (7,4,4) | Executed controls, (28,7) |
|---|---|---|---|
| `init_state_index=0` | `4e5c61b3d89ec7515a1e3336ce8e8703fb533d20f80d4d9773f6b88577f88f1d` | `d35f174cfa6c97080671c322b1b7170b6c9c2fe1f3b9c5b51fb76198f6b55b08` | `dfadfb6d39ecacf7c2a3b6abce7f8fbcce454fb8bd3f9004bb285efe1418b215` |
| `init_state_index=1` | `fde4594190e27505825d509a76096f047c52acbe0a3806998659dff33577b914` | `dfce1e7bc5c9397619a773eb24ae3939b462d9cd83c4a35bdb6fd2d1a40a5be2` | `d072db258ab384229d57725d3514845c8a245d0028be356ac014f4bfe5b3d8f9` |

Both native chunks, both control slices and the combined 28-step control sequence matched the reference bit for bit for each initial state. Timing of the first run: the first `predict_action_batch` call took 37.6 s (worker startup included a 20.6 s model load, then prompt encoding and chunk 0); later chunks took 5.5-5.6 s each.

Full-episode closed loop on the same fixed initial states (`eval.max_chunks=null`): with the standard 520-step horizon `init_state_index=0` reached `success` in 278 steps (18 chunks) and `init_state_index=1` reached `success` in 247 steps (16 chunks). In a 260-step pilot with `eval.episodes=2` per initial state, repeating the same state in one process reproduced every digest: 17/17 chunks identical for `init_state_index=0` (still truncated at 260 steps) and 16/16 identical for `init_state_index=1` (success at 247 steps), including the initial observations. `worker_memory` peaks: `max_memory_allocated` 35,178,131,968 B (32.76 GiB) and `max_memory_reserved` 35,758,538,752 B (33.30 GiB) on the NPU, host `VmHWM` 11.85 GB. Steady-state chunk inference is 5.2-5.8 s for 16-control chunks.

Wrist-camera observations come from the host's software OpenGL renderer. Across hosts, wrist frames after the first executed control can differ from a reference recorded elsewhere by up to 2/255 on a handful of pixels, and that is enough to change the next chunk. Compare fixed-sample digests against a reference recorded on the same host, or compare the adapter against a native run executed with the same observation frames.

## Limitations

- Evaluation only. SFT, RL replay and logprobs are not implemented.
- One environment per process: the native server holds one KV cache and one frame counter.
- The fixed-sample config uses an in-process simulator (`use_subproc_vector_env: false`).
- `scripts/eval_libero.py` replaces the generic evaluation worker for LingBot-VA. It has no video recording, logging backends or partial-chunk replay.
