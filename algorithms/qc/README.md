# Q-Chunking for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This project integrates a state-based Q-Chunking prototype with RLinf's embodied SAC worker. It implements a flow-matching actor, twin critics over full action chunks, Best-of-N action selection, discounted chunk rewards, and termination-aware bootstrap targets. The upstream method is described in the [Q-Chunking paper](https://arxiv.org/abs/2507.07969) and [source repository](https://github.com/ColinQiyangLi/qc).

## Supported Scope

- **RLinf source:** commit `2596b45d517a85230add0882ef70e70509d5e0a8`.
- **Environment recipe:** state-observation ManiSkill PickCube with `qc_maniskill`.
- **Implemented path:** online actor-critic training with action chunks and Best-of-N sampling. The worker reuses RLinf replay buffers and its optional demonstration-buffer mixer.

## Install

In the pinned RLinf checkout, install the embodied ManiSkill environment and activate the virtual environment it creates.

```bash
bash requirements/install.sh embodied --env maniskill_libero
source .venv/bin/activate
```

Keep the virtual environment active and switch to the RLinf-Hub root. Run the project dependency check with `uv pip`. QC uses the packages already installed by RLinf's ManiSkill setup.

```bash
uv pip install -r algorithms/qc/requirements.txt
```

## Run

From the RLinf-Hub root, pass the RLinf checkout path to the launcher. It sets `EMBODIED_PATH`, `PYTHONPATH`, and `RLINF_EXT_MODULE=qc` for the driver and Ray workers.

```bash
python algorithms/qc/launch.py /path/to/RLinf
```

The config uses 8 training environments, 4 evaluation environments, 4 actions per chunk, and 8 Best-of-N candidates with `pd_ee_delta_pos`. The training rollout spans 48 primitive steps. Evaluation spans 52 steps, which covers the 50-step episode limit and is divisible by 4. Evaluation samples candidates at temperature 1.0 so it uses Best-of-N.

## Compare Chunk Lengths and Evaluate

Run the same recipe with action horizons 1 and 4, and save weights at step 20. Compare success rate against collected primitive steps. Report the update count and replay warm-up rule as well, since a shorter chunk yields more replay entries per rollout. For mixed replay, prepare a separate checkpoint for each chunk length from the same demonstrations.

The single-worker recipe adds one trajectory shard to replay per runner step. Both horizons use an eight-shard warm-up, and the first optimizer update is scheduled for step 8.

```bash
python algorithms/qc/launch.py /path/to/RLinf actor.model.num_action_chunks=1 runner.save_interval=20 runner.logger.experiment_name=qc_pick_cube_h1
python algorithms/qc/launch.py /path/to/RLinf actor.model.num_action_chunks=4 runner.save_interval=20 runner.logger.experiment_name=qc_pick_cube_h4
```

Evaluate the saved weights with the same action horizon used for training. With the default log directory, the h=4 command below loads the checkpoint from step 20 and writes `eval/*` metrics.

```bash
python algorithms/qc/launch.py /path/to/RLinf runner.only_eval=true actor.model.num_action_chunks=4 runner.logger.experiment_name=qc_pick_cube_h4_eval runner.ckpt_path=../results/qc_pick_cube_h4/checkpoints/global_step_20/actor/model_state_dict/full_weights.pt
```

## Mix Offline Demonstrations

Download and unpack the pinned [ManiSkill PickCube demonstrations](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/blob/bedb31208d5a03f343c2fbe329744856d7869724/demos/PickCube-v1.zip) under the RLinf-Hub root, or pass the full path to the extracted `pd_ee_delta_pos` HDF5 file. Keep its matching JSON file alongside it. The CPU simulator needs a working Vulkan renderer, such as Mesa lavapipe on a headless host.

```bash
export RLINF_ROOT=/path/to/RLinf
PYTHONPATH="$RLINF_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  EMBODIED_PATH="$RLINF_ROOT/examples/embodiment" \
  python algorithms/qc/prepare_pickcube_demos.py \
  PickCube-v1/rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5 qc-demos --episodes 64
```

With `--episodes 64`, the converter tries up to 64 episodes marked successful in the source data. It replays each episode once and keeps those that reach success on the CPU. It saves the same transitions in `qc-demos/h1` and `qc-demos/h4`. The `qc-demos/manifest.json` records the source episode IDs and total executed steps.

The converter stores commands within the simulator's normalized action bounds. Regenerate demonstration buffers produced before this clipping step was added.

Run with RLinf's demonstration buffer enabled. RLinf draws half of each batch from online replay and half from the demonstration buffer after both buffers reach their configured minimums.

```bash
export QC_DEMO_PATH="$PWD/qc-demos/h4"
python algorithms/qc/launch.py "$RLINF_ROOT" actor.model.num_action_chunks=4 \
  '+algorithm.demo_buffer={enable_cache:true,cache_size:200,sample_window_size:200,min_buffer_size:1,auto_save:false,load_path:${oc.env:QC_DEMO_PATH}}'
```

For the comparison run, set `QC_DEMO_PATH="$PWD/qc-demos/h1"` and `actor.model.num_action_chunks=1`.

## Verify

Run the offline CPU tests from the RLinf-Hub root.

```bash
PYTHONPATH="$PWD/algorithms/qc" pytest -q -p no:cacheprovider algorithms/qc/tests
```

The expected result is `23 passed`. These tests cover chunked Bellman targets, termination and truncation, Best-of-N scoring, replay shapes, demonstration conversion, sparse reward compatibility, PickCube resets, and repeated registration. Hydra composition passed for both horizons.

### Distributed smoke test

On WSL2, RLinf's native Ray 2.47.0 workers synchronized weights, collected PickCube rollouts, and updated the actor and critic with FSDP on one RTX 4060 Laptop GPU. CPU simulation used ManiSkill 3.0.0b22, SAPIEN 3.0.3, and Mesa lavapipe. The QC config uses CPU buckets for weight synchronization. On this machine, CUDA buckets changed the live actor parameters during the second synchronization.

### PickCube chunk-length pilot

The pilot compared `h=1` and `h=4` for training seeds 1234 and 4321. The converter used `--episodes 256` and retained 65 demonstrations. A separate experiment harness initialized each actor with 8,000 BC updates on a shared split of 48 demonstrations, then mixed all 65 demonstrations with online replay for 30 updates in a single training environment. All four runs passed the weight synchronization and checkpoint checks. None of the 114 recorded training episode starts had a stale grasp flag.

Every checkpoint was evaluated on the same 16 starting observations. Step counts are cumulative and come from replay execution masks. The 30-update `h=4` run for seed 4321 executed 1,438 environment steps.

| Training seed | Online updates | Steps, h=1 | Steps, h=4 | Successes, h=1 | Successes, h=4 | Mean return, h=1 | Mean return, h=4 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1234 | 10 | 480 | 480 | 0/16 | 0/16 | 8.616 | 10.861 |
| 1234 | 20 | 960 | 960 | 0/16 | 1/16 | 6.299 | 8.297 |
| 1234 | 30 | 1,440 | 1,440 | 0/16 | 0/16 | 6.554 | 7.280 |
| 4321 | 10 | 480 | 480 | 0/16 | 1/16 | 5.925 | 7.451 |
| 4321 | 20 | 960 | 959 | 0/16 | 0/16 | 7.294 | 6.064 |
| 4321 | 30 | 1,440 | 1,438 | 0/16 | 0/16 | 7.175 | 8.058 |

The pilot used PickCube's normalized dense reward. All four final checkpoints recorded 0/16 successes.

A separate seed-4321 rerun with the Hub pilot config completed 30 updates per horizon from the saved BC weights. At 1,440 and 1,437 executed steps, the final mean returns for `h=1` and `h=4` were 7.265 and 7.394. Both recorded 0/16 successes. The WSL2 run used locally limited Ray resources.

### Reproduce the PickCube pilot

With the RLinf virtual environment active, run from the Hub root and set `RLINF_ROOT` to the RLinf checkout. Use a CPU Vulkan renderer and one GPU for FSDP. The commands convert the PickCube demonstrations, run both horizons for both seeds, and evaluate the checkpoints. If you unpacked the [demonstrations](#mix-offline-demonstrations) elsewhere, replace the HDF5 path below. Set `QC_PILOT_OUTPUT` to a fresh directory for each repeat.

```bash
export RLINF_ROOT=/path/to/RLinf
QC_PILOT_OUTPUT="$PWD/outputs/qc-pilot"
export PYTHONPATH="$RLINF_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export EMBODIED_PATH="$RLINF_ROOT/examples/embodiment"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python algorithms/qc/prepare_pickcube_demos.py \
  PickCube-v1/rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5 \
  "$QC_PILOT_OUTPUT/demos" --episodes 256 || exit 1

for seed in 1234 4321; do
  export QC_RUN="$QC_PILOT_OUTPUT/seed-$seed"
  python algorithms/qc/pickcube_pilot.py "$QC_RUN" --seed "$seed" pretrain "$QC_PILOT_OUTPUT/demos" || exit 1
  for h in 1 4; do
    export QC_FLOW_INIT="$QC_RUN/bc/flow_h$h.pt"
    export QC_DEMO_PATH="$QC_PILOT_OUTPUT/demos/h$h"
    python algorithms/qc/launch.py "$RLINF_ROOT" --config-name qc_maniskill_pilot \
      "actor.seed=$seed" "actor.model.num_action_chunks=$h" "runner.logger.experiment_name=h$h" \
      'runner.logger.log_path=${oc.env:QC_RUN}' 'actor.flow_init_path=${oc.env:QC_FLOW_INIT}' || exit 1
  done
  python algorithms/qc/pickcube_pilot.py "$QC_RUN" --seed "$seed" evaluate || exit 1
done
```

Each seed directory contains BC weights, RLinf checkpoints at updates 10, 20, and 30, and `metrics.csv`. Evaluation also includes update 0, which uses the BC flow model with a seeded critic. The CSV reports metrics for each horizon at the actual environment-step counts.

### Sparse-reward comparison

Both horizons reused saved BC weights and mixed 65 demonstrations (714 action steps) with online replay for 30 updates per run. Both training seeds shared the same 16 evaluation starts. The step counts include only executed actions.

| Training seed | Online updates | Environment steps, h=1 | Environment steps, h=4 | Eval successes, h=1 | Eval successes, h=4 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1234 | 0 | 0 | 0 | 1/16 | 1/16 |
| 1234 | 10 | 480 | 480 | 0/16 | 1/16 |
| 1234 | 20 | 960 | 959 | 0/16 | 0/16 |
| 1234 | 30 | 1,440 | 1,439 | 0/16 | 0/16 |
| 4321 | 0 | 0 | 0 | 0/16 | 0/16 |
| 4321 | 10 | 480 | 480 | 0/16 | 2/16 |
| 4321 | 20 | 960 | 960 | 0/16 | 1/16 |
| 4321 | 30 | 1,440 | 1,440 | 0/16 | 0/16 |

Only the seed-1234 `h=4` run recorded a successful training episode, between updates 10 and 20. All four final checkpoints recorded 0/16 successes on the initial evaluation starts.

### Run with sparse rewards

Run `export QC_REWARD_MODE=sparse` before the first command in the recipe above. Edit the recipe's `QC_PILOT_OUTPUT` to use a fresh directory. Keep the reward setting for demonstration conversion, online training, and evaluation.

On PickCube, sparse reward is 1 on success and 0 at other steps. The launcher checks the demonstration `manifest.json` before mixing replay.

After training, evaluate the saved checkpoints on 32 more starts with reset and PyTorch seeds 2000–2031. Run from the Hub root in the same shell with `QC_PILOT_OUTPUT` still set to the sparse pilot's output directory.

```bash
for seed in 1234 4321; do
  run="$QC_PILOT_OUTPUT/seed-$seed"
  QC_REWARD_MODE=sparse python algorithms/qc/pickcube_pilot.py "$run" --seed "$seed" evaluate \
    --reset-seed-start 2000 --eval-episodes 32 --output "$run/metrics_eval_2000_2031.csv" || exit 1
done
```

Each CSV contains 8 result rows covering both horizons at updates 0, 10, 20, and 30.

On these starts, the seed-1234 `h=4` final checkpoint reached 2/32 successes. The other three reached 0/32. Seed 1234 also reversed the ordering between horizons at update 10 compared with the initial evaluation. The two-seed pilot leaves the effect of chunk length on success rate unresolved.
