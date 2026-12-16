# GiGPO for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

GiGPO adds episode-level and step-level credit assignment to RLinf, with a CPU math package and a bounded ALFWorld training recipe using free-form generation and native FSDP2. The runtime is tested against RLinf `db0a529cefa2e2423d9f08adc0f52751750a02c2` and registers `adv_type: gigpo` through `RLINF_EXT_MODULE`.

The upstream paper is [Group-in-Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2505.10978), by Lang Feng, Zhenghai Xue, Tingcong Liu and Bo An (2025). The [reference implementation](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8) is pinned at `20bd331bdbc9026a5668e11362178e10ab7400c8`.

## Install and usage

For a CPU math check, use Python with PyTorch already installed. Run from the RLinf-Hub repository root:

```bash
python -m pip install -r algorithms/gigpo/requirements.txt
PYTHONPATH=algorithms/gigpo python -c "from gigpo_math import GiGPOConfig, compute_gigpo; print(GiGPOConfig(), callable(compute_gigpo))"
```

The command prints the default configuration and `True`. Math defaults are `gamma=1.0`, `mean_norm`, epsilon `1e-6`, and step weight `1.0`; see [configs/gigpo_math.yaml](configs/gigpo_math.yaml). The math-only requirements file records the historical audit baseline `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`.

For training, follow [RUNTIME.md](RUNTIME.md) in order: prepare the pinned RLinf environment, install runtime extras, select the checkpoint and game, register the extension, then run one GPU update. It includes the GRPO comparison, checkpoint output, metrics and error recovery. Applications with their own environment can use the [free-form interface](FREE_FORM_RUNTIME.md).

## Verification and scope

Run these portable CPU tests from the Hub root:

```bash
PYTHONPATH=algorithms/gigpo python -m unittest tests.test_contract tests.test_golden_cases tests.test_cpu_execution tests.test_package_import -v
```

The command reports 11 tests. Full runtime and source-parity checks require the environment and pinned reference described in [RUNTIME.md](RUNTIME.md#verification). The repository includes a recorded four-success ALFWorld fixture; source parity can skip cases if the reference checkout is missing. Inspect the test summary.

The retained WP2 baseline passed 181 CPU and real-artifact tests with zero skips. Bounded single-GPU and dual-GPU FSDP2 runs exercised genuine returns, gradients, parameter updates and synchronized evaluation; the exact evidence is in [RUNTIME.md](RUNTIME.md#recorded-results). Task-success improvement and paper-level benchmarks remain unestablished.

The math preserves the pinned implementation's turn-row weighting for episode statistics, including its difference from trajectory-equal weighting in paper Eq. 3. It supports `mean_norm` and `mean_std_norm`, exact pre-action Anchor grouping within each prompt group, and response masks. Float32 `mean_std_norm` can overflow for outcomes near the float32 limit. The ALFWorld recipe uses fixed microbatches, explicit episode caps, and `10 × won` step rewards; it does not support packing, dynamic batching or cross-rank load balancing.

## Citation

```bibtex
@article{feng2025group,
  title={Group-in-Group Policy Optimization for LLM Agent Training},
  author={Feng, Lang and Xue, Zhenghai and Liu, Tingcong and An, Bo},
  journal={arXiv preprint arXiv:2505.10978},
  year={2025}
}
```

## License

This contribution uses the [Apache License 2.0](LICENSE).
