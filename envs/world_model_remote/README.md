# Served World-Model Backend for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

A `remote` backend for RLinf's world-model env: instead of every training rank holding a frozen copy of the world model, each env worker sends its condition window and actions to a model served over HTTP and gets the next frames back. The scorer still runs locally. The one request adapter targets [vLLM-Omni](https://github.com/vllm-project/vllm-omni)'s `POST /v1/videos/sync`. Moved here from [RLinf#1567](https://github.com/RLinf/RLinf/pull/1567) and [RLinf#1877](https://github.com/RLinf/RLinf/pull/1877), in the shape discussed in [RLinf#1595](https://github.com/RLinf/RLinf/issues/1595).

## Supported Scope

- **RLinf version:** `main` (`2596b45`) for the offline tests; the GPU readings below come from RLinf#1567 on an earlier commit.
- **Upstream:** a vLLM-Omni server exposing `/v1/videos/sync` for the world model; the served BWM pipeline is from vLLM-Omni PR #4904, not yet in a release.
- **Capabilities:** `env.train.backend: remote` with one server or several (`server_urls[RANK % len]`), stateless per-step requests with retries, the RoboTwin action bridge, and the local scorer of the backend named by `remote.reward_backend`.
- **Limitations:** training env only, not `env.eval`; one request per env slot per step, with no batching across slots; when retries run out the training step fails. Not included: per-step seeds, history-frame noise, driver-managed server launch, offload / onload of the served model. No speed or memory gain over the local backend is claimed.

## Directory Layout

```text
envs/world_model_remote/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── bwm_robotwin_adjust_bottle_ppo_openpi_pi05_remote.yaml
├── wm_remote/
│   ├── __init__.py        # register(): the remote backend
│   ├── backend.py         # RemoteWorldModelBackend and the videos_sync adapter
│   └── client.py          # multipart POST with retries
└── tests/
    ├── fake_http_server.py
    └── test_world_model_remote.py
```

## Install

Install RLinf with the world model the scorer belongs to, from an RLinf checkout (for the BWM RoboTwin recipe, follow RLinf's BWM example). `requests` and `imageio[ffmpeg]` come with RLinf's embodied install; `requirements.txt` adds nothing. Start a vLLM-Omni server for the world model and note its URL.

## Usage

Export the module so RLinf registers the backend in the driver and every Ray worker:

```bash
export PYTHONPATH="$PWD/envs/world_model_remote${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=wm_remote
export RLINF_PATH=/path/to/RLinf
export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
```

The example extends RLinf's `bwm_robotwin_adjust_bottle_ppo_openpi_pi05` and switches the training env to `backend: remote`:

```bash
python "$EMBODIED_PATH/train_embodied_agent.py" \
    --config-path "$PWD/envs/world_model_remote/configs" \
    --config-name bwm_robotwin_adjust_bottle_ppo_openpi_pi05_remote \
    "env.train.remote.server_urls=[http://127.0.0.1:8010]" \
    env.train.remote.model=<served model id>
```

`env.train.remote` keys:

| Key | Default | Meaning |
|---|---|---|
| `server_urls` | — | non-empty list; the env worker with rank `r` uses `server_urls[r % len]` |
| `adapter` | `videos_sync` | request format, registered with `register_wm_adapter` |
| `model` | — | served model id, as the endpoint spells it |
| `prompt`, `num_inference_steps`, `fps` | `""`, `50`, `24` | generation parameters sent with each request |
| `request_timeout_s` / `warmup_timeout_s` | `300` / `1800` | the first request gets the long timeout, as it may build kernels |
| `max_retries`, `retry_backoff_s` | `2`, `1.0` | 5xx and connection errors are retried with linear backoff |
| `reward_backend` | — | local backend whose scorer runs on the returned frames, e.g. `bwm` |

The server holds no state: each step re-sends the slot's condition window and action history, which advance only after a successful response, so a retried step cannot advance the trajectory twice.

## Verification and Results

Run the offline CPU tests from the RLinf-Hub root; a localhost fake server stands in for vLLM-Omni:

```bash
PYTHONPATH="$PWD/envs/world_model_remote:$RLINF_PATH" pytest -q envs/world_model_remote/tests
```

They cover the request a step sends (fields, mp4 window, action history), padding to the 4n+1 latent grid, retries resending the same step, exhausted retries leaving the session unchanged, server selection by rank, the action bridge, and scorer borrowing. The smoke test loads the backend through `RLINF_EXT_MODULE=wm_remote` and steps RLinf's `WorldModelEnv` once against the fake server. Result on RLinf `2596b45` in the `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` image (CPU): `17 passed`.

GPU checks, from RLinf#1567 and not re-run for this move (AMD Instinct MI325X, ROCm 7.2, vLLM-Omni serving BWM):

| Check | Result |
|---|---|
| One fixed chunk, local `bwm` vs remote | both `[1, 3, 50, 480, 640]` float32 in [-1, 1]; actions sent equal the local input (max abs diff 0) |
| One PPO step of BWM RoboTwin `adjust_bottle` with pi0.5, 2 envs | exit 0; 8 of 8 requests answered 200; T5 scorer ran; losses finite; a policy weight changed |

These check the integration path, not generation quality, learning, or speed. The local-vs-remote comparison covers shape, dtype, range, and actions, not pixels.
