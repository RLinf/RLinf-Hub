# VITRA-VLA-3B

[English](README.md) | [简体中文](README.zh-CN.md)

This adapter uses [Microsoft VITRA](https://github.com/microsoft/VITRA) and its [3B checkpoint](https://huggingface.co/VITRA-VLA/VITRA-VLA-3B) to predict human hand motion on one GPU with RLinf 0.5.0.dev0 (a293781). Training, log probabilities and value estimates are unavailable.

## Installation

Start at the Hub root on Linux with Git, Python 3.10 and a CUDA 12.4 compatible driver. Install RLinf core in a separate environment because VITRA uses Transformers 4.47.1 internals that conflict with the embodied extra.

```bash
export HUB="$PWD"
RUN=$(mktemp -d ../vitra-run.XXXXXXXX)
export RUN="$(realpath "$RUN")"
python3.10 -m venv "$RUN/env"
source "$RUN/env/bin/activate"
python -m pip install --upgrade pip
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install 'rlinf @ git+https://github.com/RLinf/RLinf.git@a293781b84326ae27d61d29d784ce87dd7905b0b' -r models/vitra/requirements.txt
export PYTHONPATH="$HUB/models/vitra:$RUN"
export RLINF_EXT_MODULE=rlinf_vitra
```

## Offline tests

Use a deterministic stand-in for diffusion to check registration, masks, camera angles and input validation.

```bash
CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q models/vitra/tests
```

Expect `13 passed`.

## Ray registration test

From the Hub root, start a private local Ray instance to check extension loading, embodied registration and builder dispatch in two CPU processes. This test needs no weights.

```bash
CUDA_VISIBLE_DEVICES="" python models/vitra/tests/ray_smoke.py
```

Expect `RAY_SMOKE_OK` with two distinct process IDs.

## Usage

Request [PaliGemma access](https://huggingface.co/google/paligemma2-3b-mix-224). In the same shell, fetch the examples, processor, configuration, statistics and full VITRA checkpoint (about 15 GB).

```bash
cd "$RUN"
git clone https://github.com/microsoft/VITRA.git upstream
git -C upstream checkout b35517202b39d32a753fdd42014b2cc3c41fab58
export PYTHONPATH="$PYTHONPATH:$RUN/upstream"
ln -s upstream/examples examples
```

If you already have the assets, place `pg/`, `modelcfg.json`, `stats.json` and `vitra.pt` in `$RUN` and skip to the checksum. Otherwise download and link them in the same shell.

```bash
hf auth login
hf download google/paligemma2-3b-mix-224 --revision 8e40ab4cc5df93dfb7fd2fff754bcdff8b62ee78 --include '*.json' --local-dir pg
hf download VITRA-VLA/VITRA-VLA-3B configs/config.json statistics/dataset_statistics.json checkpoints/vitra-vla-3b.pt --revision 54f9d3299811ddbb74d237432b301917013fee52 --local-dir assets
ln -s assets/configs/config.json modelcfg.json
ln -s assets/statistics/dataset_statistics.json stats.json
ln -s assets/checkpoints/vitra-vla-3b.pt vitra.pt
```

Verify the full checkpoint from `$RUN`. Expect `vitra.pt: OK`.

```bash
echo '7f57dfd4451d68f41accab8a06bb388d6fdc2cce87ee8b31fafa7c8f01d83796  vitra.pt' | sha256sum -c -
```

Run the examples in the same directory. Replace 0 with the index of your allocated GPU.

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python -m rlinf_vitra.smoke
```

On one NVIDIA A40, the left and right examples produced `0001_actions.npy` and `0002_actions.npy`, each with shape `[1,16,102]`. The smoke test checks finite outputs and zeros for the inactive hand. Task success rates were not measured.

## Inputs and outputs

This model fragment sets `rollout.model.num_action_chunks` to 16 and `action_dim` to 102 for evaluation. Supply all five fields from a custom environment. RLinf text sampling options have no effect on action sampling.

The example loads `configs/vitra.yaml` directly. For Hydra composition, add `file://${oc.env:HUB}/models/vitra/configs` to the primary config’s `hydra.searchpath` and `vitra@rollout.model` to `defaults`. Adjust `config_file`, `statistics`, `checkpoint` and `backbone` relative to the run directory.

| env_obs key | Shape | Meaning |
| --- | --- | --- |
| `main_images` | B × H × W × 3 | uint8 RGB images |
| `task_descriptions` | B | One instruction string per image |
| `states` | B × 122 | Raw hand states, 61 values per hand, left first |
| `hand_mask` | B × 2 | Boolean flags for left and right, at least one active |
| `fov` | B × 2 | Horizontal and vertical fields of view in radians |

For right-hand prediction, supply `[False, True]` and fill the first 61 state entries with zeros. Each hand contains translation (3), global xyz Euler angles (3), joint Euler angles (45) and MANO shape coefficients (10). Use radians for all angles. The examples compute vertical field of view from the original dimensions before EXIF rotation, following upstream.

`predict_action_batch(env_obs)` defaults to evaluation mode and processes observations sequentially. It normalizes states with the matching statistics and drops the shape coefficients. The model uses FP32 weights with upstream BF16 autocast. It returns CPU FP32 actions (B × 16 × 102, 51 per hand) and metadata. Inactive channels are zeroed after denormalization.
