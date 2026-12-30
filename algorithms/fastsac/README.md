# FastSAC

[English](README.md) | [简体中文](README.zh-CN.md)

Train a stochastic policy on MuJoCo Warp Hopper with [RLinf 2e2243d7e](https://github.com/RLinf/RLinf/commit/2e2243d7edeaab1fd55d559685841f31a991036d). The CPU and CUDA recipe follows the actor, entropy and categorical critic objectives in [Holosoma FastSAC](https://github.com/amazon-far/holosoma/tree/2d1b39bf761a8c4e9eac9b0594a34da493c41dfd/src/holosoma/holosoma/agents/fast_sac). The Ray worker supports CPU only. Direct CUDA training requires PyTorch and Warp to see the same single device.

## Install

Run the commands in Bash from the RLinf-Hub root on Linux with uv installed. Use a new sibling directory for the editable RLinf checkout so the simulator can read the bundled XML. Training starts from scratch and runs without rendering.

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf-fastsac
git -C ../RLinf-fastsac checkout --detach 2e2243d7edeaab1fd55d559685841f31a991036d
uv venv --python 3.11 .venv-fastsac
source .venv-fastsac/bin/activate
uv pip install --torch-backend cpu -e ../RLinf-fastsac torch==2.11.0 numpy==2.4.6 ray==2.59.0 hydra-core==1.3.7 pytest==9.1.1 -r algorithms/fastsac/requirements.txt
```

## CPU usage

Keep the environment active. The exports let the driver and Ray worker register the `fastsac` policy loss. Add `worker=false` to both commands to run in the driver.

```bash
export PYTHONPATH="$PWD/algorithms/fastsac${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rlinf_fastsac OMP_NUM_THREADS=1 RAY_ADDRESS=local
mkdir -p outputs
out=$(mktemp -d "$PWD/outputs/fastsac.XXXXXXXX")
python -m rlinf_fastsac.train checkpoint="$out/hopper.pt"
python -m rlinf_fastsac.train resume="$out/hopper.pt" steps=3 checkpoint="$out/resumed.pt"
```

The first run collects 24 transitions and performs 5 updates. The second restores the networks, optimizers, temperature, replay buffer and random generator states. It resets Hopper and runs 3 more steps in each of 4 environments, adding 12 transitions and reaching 36 transitions and 8 updates. The checkpoint omits the physical state of ongoing episodes.

## Recipe

The default is `steps=6`. The extension registers the actor objective under RLinf’s `loss_type=fastsac`. In [train.yaml](configs/train.yaml), `training.worlds=4` runs four environments in parallel. Each step stores one transition per environment. After `training.warmup=8` transitions, each step samples a batch of 8 and updates the actor, both critics and the entropy temperature. Each critic projects its own soft target onto 33 atoms. Timeouts bootstrap from the final observation. A true termination always stops bootstrapping.

## Verification on CPU

With the same exports, run the offline tests first, then enable the simulator test.

```bash
unset FASTSAC_LIVE FASTSAC_CUDA
python -m pytest -q algorithms/fastsac/tests
FASTSAC_LIVE=1 python -m pytest -q algorithms/fastsac/tests
```

On an Intel Xeon Platinum 8570, the offline run passed 30 tests and skipped the CPU and CUDA simulator tests. With `FASTSAC_LIVE` enabled, 31 passed and the CUDA test was skipped. With seed 917, direct and worker checkpoints matched exactly after both runs. The final temperature was 0.099499 at update 5 and 0.099195 at update 8.

## CUDA training and resume

Reuse the RLinf checkout at `../RLinf-fastsac` and create a separate environment. The commands use the tested `cu130` build. Choose a compatible CUDA build for your system.

```bash
uv venv --python 3.11 .venv-fastsac-cuda
source .venv-fastsac-cuda/bin/activate
uv pip install --torch-backend cu130 -e ../RLinf-fastsac torch==2.11.0 numpy==2.4.6 ray==2.59.0 hydra-core==1.3.7 pytest==9.1.1 -r algorithms/fastsac/requirements.txt
```

Keep the scheduler’s `CUDA_VISIBLE_DEVICES` if it selects one device. Otherwise, set `GPU_ID` to an assigned GPU UUID and unset any multi-device list first.

Run the following commands in the activated environment. Resume on the same backend with the same training settings.

```bash
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID:?Set GPU_ID to your assigned GPU UUID}}"
export PYTHONPATH="$PWD/algorithms/fastsac${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rlinf_fastsac OMP_NUM_THREADS=1
mkdir -p outputs
out=$(mktemp -d "$PWD/outputs/fastsac-cuda.XXXXXXXX")
python -m rlinf_fastsac.train backend=cuda worker=false checkpoint="$out/hopper.pt"
python -m rlinf_fastsac.train backend=cuda worker=false resume="$out/hopper.pt" steps=3 checkpoint="$out/resumed.pt"
FASTSAC_CUDA=1 python -m pytest -q algorithms/fastsac/tests -k cuda_restore
```

The CUDA restore test passed on an NVIDIA RTX PRO 6000 Blackwell Server Edition. The two runs completed 5 and 8 cumulative updates. The CUDA test checks network weights, optimizer state, replay contents and the sampling generator before training continues in fresh episodes.

## Hopper comparison

Start at the Hub root with the CUDA environment active and a device selected as above. The optional comparison also needs [FastTD3](../fasttd3/) from the same Hub checkout. Each invocation creates a new directory for the JSONL records and final checkpoints.

```bash
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID:?Set GPU_ID to your assigned GPU UUID}}"
export RLINF_EXT_MODULE=rlinf_fastsac OMP_NUM_THREADS=1
mkdir -p outputs
comparison=$(mktemp -d "$PWD/outputs/fastsac-comparison.XXXXXXXX")
PYTHONPATH="$PWD/algorithms/fastsac:$PWD/algorithms/fasttd3${PYTHONPATH:+:$PYTHONPATH}" python algorithms/fastsac/scripts/compare_hopper.py "$comparison"
```

Both recipes use seeds 917, 918 and 919, 32 parallel environments, batches of 256 and 100,000 training transitions per seed. At initialization and every 20,000 transitions, each deterministic policy runs from the same 16 fixed initial states with a 1,000-step limit. FastSAC uses the squashed mean. FastTD3 disables exploration noise.

Throughput includes environment steps, replay and learning. It excludes setup, evaluation and checkpoint writes. Each run performs 3,094 critic updates. FastSAC updates the actor every time and FastTD3 every other time. These measurements compare the two Hub recipes on this workload. They do not establish convergence.

All six runs used the NVIDIA RTX PRO 6000 Blackwell Server Edition. Concurrent workloads on shared hardware can affect timing. Interpret the rates only within these runs. The first three numeric columns show mean episode return at 100,000 transitions for each training seed. We report the mean and sample standard deviation across seeds and average the three per-run rates for throughput.

| Algorithm | 917 | 918 | 919 | Mean ± SD | Transitions/s | Critic updates/s | Actor updates/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FastSAC | 206.1 | 257.3 | 244.4 | 235.9 ± 26.6 | 413.6 | 12.80 | 12.80 |
| FastTD3 | 124.1 | 126.3 | 166.5 | 138.9 ± 23.9 | 427.7 | 13.23 | 6.62 |

Thin lines and dots show individual runs. Bold lines and bars show means.

![Hopper evaluation return and training throughput](figures/hopper.png)
