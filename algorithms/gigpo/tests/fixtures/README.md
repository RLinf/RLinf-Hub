# Recorded ALFWorld CPU fixture

[English](README.md) | [简体中文](README.zh-CN.md)

alfworld_success.json contains 18 recorded actions from four successful TextWorld episodes across two tasks. The original ALFWorld environment executed dataset walkthrough actions; this is regression input, not a learned-policy result.

The fixture records the pinned [GiGPO environment source](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8), ALFWorld 0.4.2 and dataset json_2.1.1. Only group, gamefile and episode identifiers were renamed. Raw observations, responses, actions, rewards, done/won signals and row order were preserved exactly. CPU tests use an explicitly identified reversible byte codec, not pretrained model tokens.

The JSON provenance includes the original trajectory file digest. This fixture is covered by the project [Apache-2.0 license](../../LICENSE). Set GIGPO_SUCCESS_ARTIFACT to use your own directory containing summary.json and trajectories.jsonl instead.

The upstream ALFWorld MIT copyright and permission notice is retained in [NOTICE](NOTICE).
