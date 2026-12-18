# VITRA-VLA-3B

[English](README.md) | [简体中文](README.zh-CN.md)

使用 [Microsoft VITRA](https://github.com/microsoft/VITRA) 的 [3B 权重](https://huggingface.co/VITRA-VLA/VITRA-VLA-3B)，在 RLinf 0.5.0.dev0（a293781）中用单张 GPU 预测人手动作。目前仅支持推理，尚未实现训练、动作对数概率和价值估计。

## 安装

在 Linux 上从 Hub 仓库根目录安装 RLinf 核心包。请准备 Git、Python 3.10 和支持 CUDA 12.4 的驱动。VITRA 依赖 Transformers 4.47.1 的内部接口，请使用独立环境，避免与 RLinf 的 embodied 扩展依赖冲突。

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

## 离线测试

在 Hub 仓库根目录运行离线测试。测试用固定输出替代扩散模型，检查注册、左右手掩码、相机角度和输入校验。

```bash
CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q models/vitra/tests
```

预期结果为 `35 passed`。

## Ray 注册测试

在 Hub 仓库根目录运行以下命令，启动独立的本地 Ray 实例。两个 CPU 进程分别加载扩展，检查 embodied 模型注册和构造函数调用，无需权重。

```bash
CUDA_VISIBLE_DEVICES="" python models/vitra/tests/ray_smoke.py
```

预期输出包含 `RAY_SMOKE_OK` 和两个不同的进程 ID。

## 使用方法

即使已备好权重，也要在同一终端进入 `$RUN`，克隆指定版本的 VITRA，将源码加入 `PYTHONPATH`，再链接示例目录。

```bash
cd "$RUN"
git clone https://github.com/microsoft/VITRA.git upstream
git -C upstream checkout b35517202b39d32a753fdd42014b2cc3c41fab58
export PYTHONPATH="$PYTHONPATH:$RUN/upstream"
ln -s upstream/examples examples
```

下载前请申请 [PaliGemma 访问权限](https://huggingface.co/google/paligemma2-3b-mix-224)。以下命令下载 PaliGemma processor 配置、VITRA 配置、统计量和约 15 GB 的权重。如果已有资源，在 `$RUN` 下准备好 `pg/`、`modelcfg.json`、`stats.json` 和 `vitra.pt`，跳过下面的下载与链接命令，直接校验权重。否则在同一终端执行以下命令。

```bash
hf auth login
hf download google/paligemma2-3b-mix-224 --revision 8e40ab4cc5df93dfb7fd2fff754bcdff8b62ee78 --include '*.json' --local-dir pg
hf download VITRA-VLA/VITRA-VLA-3B configs/config.json statistics/dataset_statistics.json checkpoints/vitra-vla-3b.pt --revision 54f9d3299811ddbb74d237432b301917013fee52 --local-dir assets
ln -s assets/configs/config.json modelcfg.json
ln -s assets/statistics/dataset_statistics.json stats.json
ln -s assets/checkpoints/vitra-vla-3b.pt vitra.pt
```

在 `$RUN` 目录校验完整权重，预期输出为 `vitra.pt: OK`。

```bash
echo '7f57dfd4451d68f41accab8a06bb388d6fdc2cce87ee8b31fafa7c8f01d83796  vitra.pt' | sha256sum -c -
```

在同一目录运行两个示例。将下方的 0 替换为分配给你的单张 GPU 编号。

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python "$HUB/models/vitra/tests/gpu_smoke.py"
```

运行成功后，终端会显示两个样例的形状、`active RMS` 和 `Peak CUDA allocated bytes`。`$RUN` 下生成 `0001_actions.npy` 和 `0002_actions.npy`，形状均为 `[1,16,102]`。此前在一张 NVIDIA A40 上验证了输出数值有限，未启用的手对应的动作全为零。未评估任务成功率。

## 输入与输出

`models/vitra/configs/vitra.yaml` 是评测用的模型配置片段。自定义环境需提供下表的五个字段。配置将 `rollout.model.num_action_chunks` 设为 16，`action_dim` 设为 102。RLinf 传入的文本采样选项不会改变动作采样。

示例直接读取模型配置。如需用 Hydra 组合，在主配置中加入以下内容，并保留前面导出的 `HUB` 和 `RUN`。已有同名配置项时请合并内容。

```yaml
defaults:
  - vitra@rollout.model
  - _self_
hydra:
  searchpath: ["file://${oc.env:HUB}/models/vitra/configs"]
rollout:
  model:
    config_file: ${oc.env:RUN}/modelcfg.json
    statistics: ${oc.env:RUN}/stats.json
    checkpoint: ${oc.env:RUN}/vitra.pt
    backbone: ${oc.env:RUN}/pg
```

| env_obs 字段 | 形状 | 含义 |
| --- | --- | --- |
| `main_images` | B × H × W × 3 | uint8 RGB 图像 |
| `task_descriptions` | B | 每张图一条字符串指令 |
| `states` | B × 122 | 原始手部状态，先左后右，每只手 61 维 |
| `hand_mask` | B × 2 | 布尔值，按左、右顺序，至少启用一只手 |
| `fov` | B × 2 | 水平和垂直视场角，单位为弧度 |

单个样例仅使用右手时，传入 `[[False, True]]`，左手的 61 个位置填零。每只手包含 3 维平移、3 维全局 xyz 欧拉角、45 维关节欧拉角（角度均以弧度计）和 10 维 MANO 形状参数。示例按 EXIF 旋转前的原图宽高计算垂直视场角，与上游一致。

`predict_action_batch(env_obs)` 默认使用评测模式，按顺序逐条推理。适配器使用配套统计量归一化状态，再去掉每只手的形状参数。推理使用 FP32，与上游 `load_model` 一致，未启用 BF16 自动混合精度。返回值包括 CPU FP32 动作（B × 16 × 102，每只手 51 维）和辅助信息。反归一化后，未启用的手对应的动作全部置零。
