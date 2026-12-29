# Fast-RUA-4B on LIBERO for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This draft trains the [Fast-RUA](https://github.com/roboterax/Fast-RUA) planner through LIBERO episodes. The included tests run on CPU. The public training path still needs an end-to-end run.

## Supported Scope

- **RLinf version:** [806a80a57902ef9cd1a00e63d84a02912c6a96b3](https://github.com/RLinf/RLinf/commit/806a80a57902ef9cd1a00e63d84a02912c6a96b3) in the earlier GPU run. The recorded environment used PyTorch 2.12, Transformers 5.8.1 and SGLang 0.5.19 on ROCm. These versions describe that run, not a tested install matrix.
- **Upstream:** The adapter targets the [public LIBERO CLI](https://github.com/roboterax/Fast-RUA/blob/76cde4285fe89b47512dc12028fde914704b1dfa/examples/eval/eval_libero.sh). Supply a trusted Fast-RUA-4B-SFT checkpoint with its Qwen3.5 processor and chat template. The checkpoint revision and prompt parity with the earlier run remain unverified.
- **Capabilities:** A single-node entry point launches the agent loop and actor directly. It uses built-in GRPO and Qwen support, so no custom registry or `RLINF_EXT_MODULE` is required. The harness executes tools; LIBERO success gives reward 1 and failure gives 0. Missing verdicts discard the group.
- **Limitations:** No checkpoint export, evaluation, hardware control or multi-node routing. The earlier implementation used a different launcher and a ROCm vision projection workaround discussed in [RLinf#2126](https://github.com/RLinf/RLinf/pull/2126). This package leaves core and Transformers unchanged.

## Directory Layout

- `configs/grpo.yaml`: three updates, 32 groups of eight per update, 30 turns per episode and a 65,536-token context.
- `fast_rua/`: input generation, training driver, actor sampling, session adapter, renderer and episode service.
- `tests/test_recipe.py`: offline contracts.

## Install

Install RLinf first. From the pinned RLinf checkout, use the agentic installer on a supported platform:

```bash
bash requirements/install.sh agentic --engine sglang
```

Activate that environment. Verify that the platform provides compatible PyTorch, SGLang, `sglang-router`, `torch_memory_saver`, Ray and Qwen3.5 support before training. The installer alone has not been validated on ROCm. From the Hub root:

```bash
cd envs/fast_rua
python -m pip install -r requirements.txt
python -m pip check
```

Separately, follow [Fast-RUA setup](https://github.com/roboterax/Fast-RUA/tree/76cde4285fe89b47512dc12028fde914704b1dfa/harness/scripts/setup) for the harness and LIBERO Python environments, simulator assets and EGL libraries. Start a compatible SAM3 service with separately obtained weights. Use an isolated, disposable simulation environment without credentials or access to physical robots. Model-generated tools execute code.

## Usage

Run both terminals from `envs/fast_rua` on the same host and network namespace. In the harness environment set `FAST_RUA_ROOT` to the absolute upstream checkout, `RUA_HARNESS_LIBERO_PYTHON` to the simulator interpreter and `SAM3_URL` to the service URL. Export `RUA_HARNESS_LIBERO_ENV` and `RUA_HARNESS_EGL_DEVICE` if needed.

```bash
export PYTHONPATH="$FAST_RUA_ROOT/harness/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
python -m rua_harness.benches.run --help
python -m fast_rua.episode
```

In the RLinf environment export `RUA_MODEL` as the absolute checkpoint directory. Choose disjoint actor and rollout ranges visible to Ray. This example reserves a separate device for SAM3. Use a fresh absolute output directory outside the checkout. Start Ray with these variables available to all workers.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RUA_ACTORS=4-7 RUA_ROLLOUTS=0-1
export RUA_OUTPUT="$HOME/fast-rua-$(date +%s)"
python -m fast_rua.train --cfg job --resolve
python -m fast_rua.train
```

Leave loopback ports 18790–18792 free. Stop the episode service after training. It deletes temporary episode records. The trainer keeps the state list and diagnostics under `RUA_OUTPUT`.

## Verification and Results

For CPU tests alone, install `pytest` and `omegaconf` in a separate environment, then run from the project directory:

```bash
python -B -m pytest -q -p no:cacheprovider tests
```

Five tests passed locally. They check the shuffled list of 1,400 training states (trials 0–34), OmegaConf resolution, queue depth, tool parsing, turn deltas and the CLI/result boundary. They do not compose Hydra or run Ray.

For a GPU smoke test, inspect `updates.*.jsonl` for eight groups per rank and changed finite parameter samples on four ranks per update. Compare TensorBoard gradient norms and synchronized versions against `versions.*.jsonl`, which records the first observed generation per version per worker. Expect finite positive norms and generation on versions 1 and 2. The last sync may have no subsequent generation. The optimizer horizon is 60 steps, but the runner stops at three, before the first save at five.

An earlier native-scheduling smoke run generated on versions 1–3. The historical checkpoint used fixed-order scheduling and separate held-out evaluation. Neither run tested this package. A longer historical run hit a GPU memory access fault; long-run stability remains open.
