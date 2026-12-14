# 复现八卡数学推理训练

[English](REPRODUCE.md) | [简体中文](REPRODUCE.zh-CN.md)

200 轮训练和断点恢复实验共用同一份训练集，都采用 GRPO 优势。先按[项目说明](README.zh-CN.md)安装环境、下载模型和数据，执行到定义 `GSPO_RUN` 为止。接下来在同一个 Bash 终端、Hub 根目录运行。

## 准备训练集

下载 [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) 和 [AIME 2024](https://huggingface.co/datasets/Maxwell-Jia/AIME_2024)，仅用题面筛除训练集中的重叠题目。训练不使用这两个数据集的答案。

```bash
hf download HuggingFaceH4/MATH-500 test.jsonl --repo-type dataset \
  --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be --local-dir "$GSPO_WORK/data"
hf download Maxwell-Jia/AIME_2024 aime_2024_problems.parquet --repo-type dataset \
  --revision 8d88b2876a82a080e2f172cc9b25d0d9d2cb4792 --local-dir "$GSPO_WORK/data"
```

筛选脚本保留 Boba 原始提示和行序，只在匹配时规范化题面。除了完全匹配的题目，脚本还会排除高度相似的题目。它将题面切成长度为 9 的字符片段，去重后计算 Dice 相似度，阈值为 0.80。训练题至少要有 30 个不同片段才做近似匹配。

运行下列命令重新生成 `train.jsonl` 并核对 SHA-256。脚本会覆盖运行目录中的同名文件。

```bash
export GSPO_TRAIN_JSONL="$GSPO_WORK/data/train.jsonl"
python - <<'PY'
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

out = Path(os.environ["GSPO_TRAIN_JSONL"])
data = out.parent

def key(s):
    s = unicodedata.normalize("NFKC", s).strip()
    s = re.sub(r"\\(?:left|right)(?![a-zA-Z])|\\[,;! ]|\$|\\[()[\]]", "", s)
    return re.sub(r"\s+", "", s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")).rstrip(".")

def grams(s):
    s = s.lower()
    return {s[i:i+9] for i in range(len(s) - 8)}

hold = {key(json.loads(line)["problem"]) for line in (data / "test.jsonl").open()}
hold.update(key(x["Problem"]) for x in pq.read_table(data / "aime_2024_problems.parquet").to_pylist())
assert len(hold) == 530
index = defaultdict(list)
sizes = {}
for q in hold:
    parts = grams(q)
    sizes[q] = len(parts)
    for part in parts:
        index[part].append(q)

def overlaps(q):
    if q in hold:
        return True
    parts = grams(q)
    if len(parts) < 30:
        return False
    hits = Counter(t for part in parts for t in index.get(part, ()))
    return any(10 * n >= 4 * (len(parts) + sizes[t]) for t, n in hits.items())

seen, ids, rows = set(), set(), []
for line in (data / "AReaL-boba-106k.jsonl").open():
    x = json.loads(line)
    q = key(x["prompt"].split("<｜User｜>")[-1].rsplit("Please reason step by step", 1)[0])
    if q in seen or x["query_id"] in ids or x["solutions"][0].strip() in ("", r"\boxed{}"):
        continue
    if not overlaps(q):
        seen.add(q)
        ids.add(x["query_id"])
        rows.append(x)

tok = AutoTokenizer.from_pretrained(os.environ["GSPO_MODEL_PATH"], use_fast=False, local_files_only=True)
with out.open("w", encoding="utf-8") as f:
    for start in range(0, len(rows), 512):
        batch = rows[start:start+512]
        tokens = tok([x["prompt"] for x in batch], truncation=False, padding=False)["input_ids"]
        for row, seq in zip(batch, tokens):
            if len(seq) <= 1024:
                print(json.dumps(row, ensure_ascii=False), file=f)
digest = hashlib.sha256(out.read_bytes()).hexdigest()
assert digest == "df83a1edf38950d355209bd6b0ff9cf3c4e2c019ef7602a4d62431ab2e6089c7", digest
print(sum(1 for _ in out.open()), digest)
PY
```

原始数据有 106,109 行。筛选排除了与评测题完全匹配的 8 行、高度相似的 19 行、重复的 15,537 行、答案为空的 688 行和提示超过 1,024 个 token 的 60 行。预期保留 **89,797** 行。

复现 200 轮训练请返回[训练与断点恢复](README.zh-CN.md#训练与断点恢复)一节。要单独验证断点恢复，请继续执行以下步骤。

## 训练与恢复

请独占一台配备 8 张 A800 80 GB 的节点，为两份检查点预留约 60 GiB 空间。

每轮采样 16 道题，每题生成 8 条回答。每轮更新两次，每次使用 64 条回答，每卡微批含 1 条回答。序列总长度上限为 18,432，其中提示最多占 1,024 个 token，生成部分最多占 17,408 个 token。以下命令运行 10 轮并保存第 10 轮的检查点。

```bash
run=$(mktemp -d "$GSPO_WORK/ten-XXXXXX")
"${GSPO_RUN[@]}" "runner.output_dir=$run" \
  runner.max_steps=10 runner.save_interval=10 runner.resume_dir=null
```

训练正常退出后，检查 actor 和数据读取状态。另起进程恢复训练，结果写入新目录。`runner.max_steps` 表示累计轮数，设为 11 即再跑一轮。

```bash
ckpt="$run/gspo-token-math-fsdp/checkpoints/global_step_10"
test -s "$ckpt/data/data.pt" &&
  test -s "$ckpt/actor/dcp_checkpoint/.metadata" &&
  resume=$(mktemp -d "$GSPO_WORK/resume-XXXXXX") &&
  "${GSPO_RUN[@]}" "runner.output_dir=$resume" \
  runner.max_steps=11 runner.save_interval=1 "runner.resume_dir=$ckpt"
```

日志应先出现 `Setting global step to 10`，随后出现 `Step limit given by max_steps=11 reached`。恢复后的检查点位于 `"$resume/gspo-token-math-fsdp/checkpoints/global_step_11"`。

## 实测结果

| 指标                       | 前 10 轮 | 恢复后 1 轮 |
| -------------------------- | -------: | ----------: |
| 回答数                     |    1,280 |         128 |
| 梯度非零的更新次数         |  20 / 20 |       2 / 2 |
| 第一个小批次的平均裁剪比例 |       0% |          0% |
| 第二个小批次的平均裁剪比例 |   10.94% |      11.77% |
| 339 个参数状态的 Adam 步数 |       20 |          22 |

RLinf `b5527871` 在最后一轮写入 TensorBoard 前就返回了。使用原生启动器时，前 20 次更新中有 18 次写入 TensorBoard。续训只跑一轮，因此没有写入新的标量，请用日志和第 11 轮的检查点确认恢复成功。实测时在驱动进程返回前额外记录了指标，与 TensorBoard 重叠的 261 个标量均在容差内一致。

恢复后首批 16 个训练样本的行号均与检查点中的数据读取状态吻合。两份检查点之间有 339 个模型张量发生变化，说明续训后优化器继续更新了权重。
