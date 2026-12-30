# RoboArena policy server

[English](README.md) | [简体中文](README.zh-CN.md)

Serve an RLinf joint-position policy for local evaluation with the official RoboArena WebSocket client. The adapter is tested with RLinf `8b01da9`. [RoboArena source](https://github.com/robo-arena/roboarena/tree/a07f93db004e2357aee931069a7011d7e52774ed)

## Install

Activate your Python 3.12 RLinf environment with your policy's dependencies installed, then switch to the Hub root. Use `uv` to install the WebSocket dependency into that environment and add the pinned RoboArena checkout to the import path. [RLinf quick start](https://github.com/RLinf/RLinf/tree/8b01da94bbc1c8acf59c978791d86716fc2b1f0f#quick-start)

```bash
uv pip install --python "$(command -v python)" -r envs/roboarena/requirements.txt
git clone https://github.com/robo-arena/roboarena.git .roboarena
git -C .roboarena checkout a07f93db004e2357aee931069a7011d7e52774ed
export PYTHONPATH="$PWD/envs/roboarena:$PWD/.roboarena${PYTHONPATH:+:$PYTHONPATH}"
```

## Run

Use a standalone RLinf model YAML with `model_type`, `precision`, `is_lora`, and the checkpoint settings your model expects. Export `RLINF_EXT_MODULE` for an externally registered model. The model must implement `predict_action_batch` for evaluation. [RLinf model registration](https://github.com/RLinf/RLinf/blob/8b01da94bbc1c8acf59c978791d86716fc2b1f0f/docs/source-en/rst_source/extending/new_model_fsdp.rst)

Set `horizon` to the number of actions the policy returns per call. The default is 1. Start the server with `<model-yaml>` replaced by the path to your model config. [Server configuration](configs/server.yaml)

```bash
python -m roboarena_hub.serve "<model-yaml>" --config envs/roboarena/configs/server.yaml
```

The server listens on `127.0.0.1:8000`. It sends the policy two batched RGB uint8 images in HWC layout, 224 × 224 by default. Set `main_camera` and `wrist_camera` to map RoboArena camera keys to RLinf's `main_images` and `wrist_images`. The defaults are `observation/exterior_image_1_left` and `observation/wrist_image_left`. Choose between exterior cameras 1 and 2 and the wrist camera, each with a `_left` or `_right` suffix. The handshake requests the views that cover both selections.

The adapter sends `task_descriptions` as a one-element list and `states` as `[1, 8]` float32 in RoboArena order. Joint positions occupy indices 0–6 and the gripper position occupies index 7. Preserve this order and RoboArena units in the policy's floating-point `[1, horizon, 8]` output. Use absolute joint positions and a gripper command. The client receives the complete `[horizon, 8]` float32 chunk.

For a policy with an action queue, expose a synchronous `reset()` that clears episode state. The server calls it before the first observation of a connection and on each WebSocket reset request. A policy with this hook serves one client at a time. Stateless policies can omit the hook and serve multiple clients.

In a second terminal, activate the same environment and repeat the `PYTHONPATH` export from the Hub root. Use the official client to check the handshake. The command prints `joint_position` after connecting.

```bash
python -c 'from roboarena.policy_client import WebsocketClientPolicy; print(WebsocketClientPolicy("127.0.0.1", 8000).get_server_metadata()["action_space"])'
```

## Verification

Install pytest in the same environment. The CPU contract tests use a local loopback connection and test policies.

```bash
uv pip install --python "$(command -v python)" pytest
python -m pytest -q envs/roboarena/tests
```

The 19 CPU tests passed on macOS arm64 with Python 3.12.16. The official client verified camera mapping, joint and gripper order, action chunks, and that episode reset and reconnect discard queued actions. A separate CLI run served six exact action chunks across two simultaneous stateless client connections and a reconnect. Evaluation with trained weights, the hosted platform and physical hardware remains pending.
