# Recorded ALFWorld CPU Fixture

[English](README.md) | [简体中文](README.zh-CN.md)

`alfworld_success.json` stores 18 recorded actions from four successful TextWorld episodes across two tasks. The original ALFWorld environment executed dataset walkthrough actions to provide deterministic regression input for offline CPU tests.

The recording comes from the pinned [GiGPO environment source](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8), ALFWorld `0.4.2`, and dataset `json_2.1.1`. Only `group`, `gamefile`, and `episode` identifiers were renamed; raw observations, responses, actions, rewards, `done`/`won` signals, and row order remain unchanged. Offline CPU tests encode text with an explicit reversible byte codec to stay independent of pretrained tokenizers.

The JSON provenance records the original trajectory file digest, and this fixture is distributed under the project [Apache-2.0 license](../../LICENSE). Set `GIGPO_SUCCESS_ARTIFACT` to point to a custom directory containing `summary.json` and `trajectories.jsonl` to test against your own recording.

The upstream ALFWorld MIT copyright and permission notice is preserved in [NOTICE](NOTICE).
