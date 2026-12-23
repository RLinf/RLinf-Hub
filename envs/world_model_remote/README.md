# Served World-Model Backend for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

A `remote` backend for RLinf's world-model env: instead of every training rank holding a frozen copy of the world model, each env worker sends its condition window and actions to a model served over HTTP and gets the next frames back. The scorer still runs locally. The one request adapter targets [vLLM-Omni](https://github.com/vllm-project/vllm-omni)'s `POST /v1/videos/sync`. Moved here from [RLinf#1567](https://github.com/RLinf/RLinf/pull/1567) and [RLinf#1877](https://github.com/RLinf/RLinf/pull/1877), in the shape discussed in [RLinf#1595](https://github.com/RLinf/RLinf/issues/1595).

## Supported Scope

- **RLinf version:** `main` (`2596b45`) for the offline tests; the GPU readings below come from RLinf#1567 on an earlier commit.
- **Upstream:** a vLLM-Omni server exposing `/v1/videos/sync` for the world model; the served BWM pipeline is from [vLLM-Omni#4904](https://github.com/vllm-project/vllm-omni/pull/4904), not yet in a release.
- **Capabilities:** `env.train.backend: remote` with one server or several (`server_urls[RANK % len]`), stateless per-step requests with retries, the RoboTwin action bridge, and the local scorer of the backend named by `remote.reward_backend`.
- **Limitations:** training env only, not `env.eval`; one request per env slot per step, with no batching across slots; when retries run out the training step fails. The backend rejects `retain_action: False` and `condition_frame_length` below 2. Not included: per-step seeds, history-frame noise, driver-managed server launch, offload / onload of the served model. No speed or memory gain over the local backend is claimed.

## Directory Layout

```text
envs/world_model_remote/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── remote/
│       └── bwm_robotwin_adjust_bottle.yaml   # env.train.remote for RLinf's BWM recipe
├── wm_remote/
│   ├── __init__.py        # register(): the remote backend
│   ├── backend.py         # RemoteWorldModelBackend and the videos_sync adapter
│   └── client.py          # multipart POST with retries
└── tests/
    ├── fake_http_server.py
    └── test_world_model_remote.py
```

## Install

The training side is RLinf's BWM RoboTwin setup. In an RLinf checkout, install the openpi model and the RoboTwin environment, then BWM and its assets, as in RLinf's [BWM example](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/bwm.html):

```bash
pip install rlinf-cli
rlinf install embodied --model openpi --env robotwin && source .venv/bin/activate
```

`requests` and `imageio[ffmpeg]` come with RLinf's embodied install; `requirements.txt` adds nothing. The offline tests need only RLinf, `pytest`, `requests` and `imageio[ffmpeg]`, for example the `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` image.

The world model runs in a vLLM-Omni server built from [vLLM-Omni#4904](https://github.com/vllm-project/vllm-omni/pull/4904), which serves BWM on `/v1/videos/sync`. The server has its own environment, separate from RLinf's `.venv`. Prepare the BWM serving weights as that PR describes, then start the server in that environment:

```bash
vllm serve <path-to-bwm-serving-weights> --omni --port 8010
```

Note the model id the server lists at `GET /v1/models`; that id is `<served_model_id>` below.

## Usage

In a shell with RLinf's `.venv` active, from the RLinf-Hub root, export the module so RLinf registers the backend in the driver and every Ray worker:

```bash
export PYTHONPATH="$PWD/envs/world_model_remote${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=wm_remote
export RLINF_PATH=<path-to-rlinf>
export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
```

The launch runs RLinf's `bwm_robotwin_adjust_bottle_ppo_openpi_pi05` recipe, switches the training env to `backend: remote`, and adds `configs/remote/bwm_robotwin_adjust_bottle.yaml` as `env.train.remote`. That file sets `reward_backend: bwm`, so the local side still reads the recipe's `/path/to/...` placeholders for the pi0.5 checkpoint, the initial frames, the action bridge and the T5 reward model; the BWM weight paths are not read. Download those assets as in the BWM example and launch from the RLinf-Hub root:

```bash
python "$EMBODIED_PATH/train_embodied_agent.py" \
    --config-path "$EMBODIED_PATH/config" \
    --config-name bwm_robotwin_adjust_bottle_ppo_openpi_pi05 \
    "hydra.searchpath=[file://$PWD/envs/world_model_remote/configs]" \
    +remote@env.train.remote=bwm_robotwin_adjust_bottle \
    env.train.backend=remote \
    "env.train.remote.server_urls=[http://127.0.0.1:8010]" \
    env.train.remote.model=<served_model_id> \
    actor.model.model_path=/path/to/robotwin_adjust_bottle_pi05_single_view_sft \
    actor.model.openpi_data.norm_stats_path=/path/to/robotwin_adjust_bottle_pi05_single_view_sft/assets/robotwin_clean \
    env.train.initial_image_path=/path/to/robotwin_adjust_bottle_init_frames/ \
    env.train.action_bridge.urdf_path=/path/to/RoboTwin/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf \
    env.train.action_bridge.srdf_path=/path/to/RoboTwin/assets/embodiments/aloha-agilex/srdf/arx5_description_isaac.srdf \
    env.train.action_bridge.stat_path=/path/to/boundless-world-model/demo/stat.json \
    env.train.reward_model.from_pretrained=/path/to/robotwin_adjust_bottle_t5_reward/reward_model.pt \
    env.train.reward_model.t5_model_name=/path/to/t5-base
```

`env.train.remote` keys:

| Key | Default | Meaning |
|---|---|---|
| `server_urls` | — | non-empty list; the env worker with rank `r` uses `server_urls[r % len]` |
| `adapter` | `videos_sync` | request format, registered with `wm_remote.backend.register_wm_adapter` |
| `model` | — | required; served model id, as `GET /v1/models` lists it |
| `prompt`, `fps` | `""`, `24` | generation parameters sent with each request |
| `num_inference_steps` | `env.train.num_inference_steps` | denoising steps sent with each request |
| `request_timeout_s` / `warmup_timeout_s` | `300` / `1800` | the first request gets the long timeout, as it may build kernels |
| `max_retries`, `retry_backoff_s` | `2`, `1.0` | HTTP 500, 502, 503, 504 and connection errors are retried with linear backoff |
| `reward_backend` | — | local backend whose scorer runs on the returned frames, e.g. `bwm` |

The server holds no state: each step re-sends the slot's condition window and action history, which advance only after every slot of the batch has its response, so a retried step cannot advance a trajectory twice.

## Verification and Results

Run the offline CPU tests from the RLinf-Hub root; a localhost fake server stands in for vLLM-Omni:

```bash
export RLINF_PATH=<path-to-rlinf>
PYTHONPATH="$PWD/envs/world_model_remote:$RLINF_PATH" pytest -q envs/world_model_remote/tests
```

The tests cover:

- **Requests:** the fields, mp4 window and action history a step sends, padding to the 4n+1 latent grid, server selection by rank, the action bridge, and scorer borrowing.
- **Retries:** a retry resends the same step; exhausted retries leave the session unchanged, and a failed slot leaves the whole batch unadvanced.
- **Validation:** invalid settings, initial windows, action shapes and truncated server videos are rejected with expected-vs-found errors.
- **Integration:** the launch command's overrides compose on RLinf's BWM recipe into a working backend, and a smoke test loads the backend through `RLINF_EXT_MODULE=wm_remote` and steps RLinf's `WorldModelEnv` once against the fake server.

Result on RLinf `2596b45` in the `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` image (CPU): `41 passed`.

GPU checks, from RLinf#1567 and not re-run for this move (AMD Instinct MI325X, ROCm 7.2, vLLM-Omni serving BWM):

| Check | Result |
|---|---|
| One fixed chunk, local `bwm` vs remote | both `[1, 3, 50, 480, 640]` float32 in `[-1, 1]`; actions sent equal the local input (max abs diff 0) |
| One PPO step of BWM RoboTwin `adjust_bottle` with pi0.5, 2 envs | exit 0; 8 of 8 requests answered 200; T5 scorer ran; losses finite; a policy weight changed |

These check the integration path, not generation quality, learning, or speed. The local-vs-remote comparison covers shape, dtype, range, and actions, not pixels.
