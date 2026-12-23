# RoboTwin adjust_bottle Extra Seeds for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

513 more `adjust_bottle` initial states for [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) in RLinf. RLinf's `train_seeds.json` lists 1000 `adjust_bottle` seeds within 0–1262; this file adds seeds from 1263–1902 that pass RoboTwin's own expert acceptance rule, in the same format, for RLinf's `seeds_path`. Moved here from [RLinf#1952](https://github.com/RLinf/RLinf/pull/1952); the screening is described in [RLinf#1951](https://github.com/RLinf/RLinf/issues/1951).

## Supported Scope

- **RLinf version:** `main` (`2596b45`).
- **Upstream:** RoboTwin `0008ae6`, task config `demo_clean`, embodiment aloha-agilex, SAPIEN 3.0.1, cuRobo planner.
- **Capabilities:** a seed file any RoboTwin `adjust_bottle` recipe can point `seeds_path` at, a launch command for RLinf's PPO recipe, and the screening script that produced the file.
- **Limitations:** one task, screened under `demo_clean`, not `demo_randomized`.

## Directory Layout

```text
envs/robotwin_extra_seeds/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── extra_seeds.yaml   # seeds_path as an env.train fragment
├── seeds/
│   └── adjust_bottle_extra_seeds.json
├── robotwin_extra_seeds/
│   ├── __init__.py        # SEEDS_PATH
│   └── screen.py          # the screening script (entry point)
└── tests/
    └── test_robotwin_extra_seeds.py
```

## Install

From an RLinf checkout, install RLinf with RoboTwin, then download the RoboTwin assets and the Pi0.5 SFT checkpoint as in RLinf's [RoboTwin example](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/robotwin.html):

```bash
bash requirements/install.sh embodied --model openpi --env robotwin
```

The seeds are data; `requirements.txt` adds nothing.

## Usage

Point a recipe's `env.train.seeds_path` at `envs/robotwin_extra_seeds/seeds/adjust_bottle_extra_seeds.json`. The command below runs RLinf's `robotwin_adjust_bottle_ppo_openpi_pi05` recipe with that override; `configs/extra_seeds.yaml` holds the same key for recipes that compose it. The recipe reads its eval seeds from `$REPO_PATH`, and RLinf's RoboTwin env imports RoboTwin's modules; `train_embodied_agent.py` sets neither, so export `REPO_PATH` and put both checkouts on `PYTHONPATH`, as RLinf's `sim_env.sh` does. From the RLinf-Hub root, launch with the RoboTwin and checkpoint paths:

```bash
export RLINF_HUB_PATH="$PWD"
export RLINF_PATH=<path-to-RLinf>
export ROBOTWIN_PATH=<path-to-RoboTwin>
export REPO_PATH="$RLINF_PATH"
export PYTHONPATH="$RLINF_PATH:$ROBOTWIN_PATH${PYTHONPATH:+:$PYTHONPATH}"
export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
python "$EMBODIED_PATH/train_embodied_agent.py" \
    --config-path "$EMBODIED_PATH/config" \
    --config-name robotwin_adjust_bottle_ppo_openpi_pi05 \
    env.train.seeds_path="$RLINF_HUB_PATH/envs/robotwin_extra_seeds/seeds/adjust_bottle_extra_seeds.json" \
    env.train.assets_path="$ROBOTWIN_PATH" \
    env.eval.assets_path="$ROBOTWIN_PATH" \
    actor.model.model_path=<path-to-pi05-checkpoint>
```

`<path-to-RLinf>` is the RLinf checkout, `<path-to-RoboTwin>` the RoboTwin checkout holding the downloaded assets and `<path-to-pi05-checkpoint>` the `RLinf-Pi05-RoboTwin-SFT-adjust_bottle` checkpoint.

To use both seed sets, merge the two `success_seeds` lists into one file of the same format.

To rescreen, run the script from a RoboTwin checkout (`<path-to-RoboTwin>`); `<path-to-RLinf-Hub>` is the absolute path of the RLinf-Hub root. The script appends one JSONL record per seed and resumes after a kill, skipping seeds already in `--out`, so use one `--out` file per task config:

```bash
export RLINF_HUB_PATH=<path-to-RLinf-Hub>
cd <path-to-RoboTwin>
PYTHONPATH="$RLINF_HUB_PATH/envs/robotwin_extra_seeds" python -m robotwin_extra_seeds.screen \
    --config task_config/demo_clean.yml --out screen.jsonl --seeds 1263-1902
PYTHONPATH="$RLINF_HUB_PATH/envs/robotwin_extra_seeds" python -m robotwin_extra_seeds.screen \
    --out screen.jsonl --write-seeds adjust_bottle_extra_seeds.json
```

A seed is accepted when `setup_demo(seed)` followed by `play_once()` leaves `plan_success and check_success()` true, the rule RoboTwin's data collection uses; any exception, such as `UnStableError`, rejects it, and its record keeps the exception type and message.

## Verification and Results

Run the offline CPU tests from the RLinf-Hub root, with `RLINF_PATH` exported as in Usage:

```bash
PYTHONPATH="$PWD/envs/robotwin_extra_seeds:$RLINF_PATH" pytest -q envs/robotwin_extra_seeds/tests
```

Result on RLinf `2596b45` in the `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` image (CPU): `20 passed`. The tests cover:

- the seed file: format, range, and no overlap with RLinf's `train_seeds.json` or `eval_seeds.json`;
- the screening script: RoboTwin's acceptance rule in `judge`, resuming after a line cut off by a kill, rejecting bad `--seeds` ranges, and `--write-seeds` reproducing the file and refusing a log it cannot export;
- RLinf: its recipe composing with the Usage override and environment variables, the config fragment pointing at the seed file, and `RoboTwinEnv` reading the seeds from a `seeds_path` outside the RLinf repo.

Screening results, from RLinf#1951 and not re-run for this move:

- On seeds 0–199 the screen agrees with `train_seeds.json` on 198 of 200 (154 accepted by both, 44 rejected by both, 2 accepted only by the existing list).
- On 1263–1902, 513 of 640 seeds were accepted; 119 were rejected with `UnStableError` and 8 because the expert failed.
- Each accepted seed was reset in RLinf's RoboTwin env on AMD GPUs (ROCm) by calling `setup_demo` on that exact seed and rendering the first frame, bypassing the vector env's retry on `seed + 1`. All 513 passed; 16 seeds rejected with `UnStableError` all failed the same check.
