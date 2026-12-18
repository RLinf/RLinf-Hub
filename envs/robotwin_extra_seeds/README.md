# RoboTwin adjust_bottle Extra Seeds for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

513 more `adjust_bottle` initial states for [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) in RLinf. RLinf's `train_seeds.json` lists 1000 `adjust_bottle` seeds within 0–1262; this file adds seeds from 1263–1902 that pass RoboTwin's own expert acceptance rule, in the same format, for RLinf's `seeds_path`. Moved here from [RLinf#1952](https://github.com/RLinf/RLinf/pull/1952); the screening is described in [RLinf#1951](https://github.com/RLinf/RLinf/issues/1951).

## Supported Scope

- **RLinf version:** `main` (`2596b45`).
- **Upstream:** RoboTwin `0008ae6`, task config `demo_clean`, embodiment aloha-agilex, SAPIEN 3.0.1, cuRobo planner.
- **Capabilities:** a seed file any RoboTwin `adjust_bottle` recipe can point `seeds_path` at, an example PPO config, and the screening script that produced the file.
- **Limitations:** one task, screened under `demo_clean`, not `demo_randomized`.

## Directory Layout

```text
envs/robotwin_extra_seeds/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── robotwin_adjust_bottle_ppo_openpi_pi05_extra_seeds.yaml
├── seeds/
│   └── adjust_bottle_extra_seeds.json
├── robotwin_extra_seeds/
│   ├── __init__.py        # SEEDS_PATH
│   └── screen.py          # the screening script (entry point)
└── tests/
    └── test_robotwin_extra_seeds.py
```

## Install

Install RLinf with RoboTwin, from an RLinf checkout, and set up RoboTwin's assets as in RLinf's RoboTwin example:

```bash
bash requirements/install.sh embodied --model openpi --env robotwin
```

The seeds are data; `requirements.txt` adds nothing.

## Usage

Point a recipe's `env.train.seeds_path` at the file. The example extends RLinf's `robotwin_adjust_bottle_ppo_openpi_pi05`:

```bash
export RLINF_HUB_PATH="$PWD"
export RLINF_PATH=/path/to/RLinf
export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
python "$EMBODIED_PATH/train_embodied_agent.py" \
    --config-path "$PWD/envs/robotwin_extra_seeds/configs" \
    --config-name robotwin_adjust_bottle_ppo_openpi_pi05_extra_seeds
```

To use both seed sets, merge the two `success_seeds` lists into one file of the same format.

To rescreen, run the script from a RoboTwin checkout; it appends one JSONL record per seed and resumes after a kill:

```bash
cd /path/to/RoboTwin
PYTHONPATH="$RLINF_HUB_PATH/envs/robotwin_extra_seeds" python -m robotwin_extra_seeds.screen \
    --config task_config/demo_clean.yml --out screen.jsonl --seeds 1263-1902
PYTHONPATH="$RLINF_HUB_PATH/envs/robotwin_extra_seeds" python -m robotwin_extra_seeds.screen \
    --out screen.jsonl --write-seeds adjust_bottle_extra_seeds.json
```

A seed is accepted when `setup_demo(seed)` followed by `play_once()` leaves `plan_success and check_success()` true, the rule RoboTwin's data collection uses; any exception, such as `UnStableError`, rejects it.

## Verification and Results

Run the offline CPU tests from the RLinf-Hub root:

```bash
PYTHONPATH="$PWD/envs/robotwin_extra_seeds:$RLINF_PATH" pytest -q envs/robotwin_extra_seeds/tests
```

They check the file's format and range, that no seed overlaps RLinf's `train_seeds.json`, that the script's `--write-seeds` reproduces the file from screen records, and that RLinf's `RoboTwinEnv` reads the seeds from a `seeds_path` outside the RLinf repo. Result on RLinf `2596b45` in the `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` image (CPU): `4 passed`.

Screening results, from RLinf#1951 and not re-run for this move:

- On seeds 0–199 the screen agrees with `train_seeds.json` on 198 of 200 (154 accepted by both, 44 rejected by both, 2 accepted only by the existing list).
- On 1263–1902, 513 of 640 seeds were accepted; 119 were rejected with `UnStableError` and 8 because the expert failed.
- Each accepted seed was reset in RLinf's RoboTwin env on AMD GPUs (ROCm) by calling `setup_demo` on that exact seed and rendering the first frame, bypassing the vector env's retry on `seed + 1`. All 513 passed; 16 seeds rejected with `UnStableError` all failed the same check.
