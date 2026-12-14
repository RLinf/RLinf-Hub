# Reproduce the eight-GPU math run

[English](REPRODUCE.md) | [简体中文](REPRODUCE.zh-CN.md)

Both the 200-rollout run and the checkpoint recovery test use the same training split and GRPO advantages. Follow the [setup and download steps](README.md) through the `GSPO_RUN` definition. Continue in the same Bash shell at the Hub root.

## Prepare the training split

Download [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) and [AIME 2024](https://huggingface.co/datasets/Maxwell-Jia/AIME_2024) to screen for overlap. Their answers play no role in training.

```bash
hf download HuggingFaceH4/MATH-500 test.jsonl --repo-type dataset \
  --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be --local-dir "$GSPO_WORK/data"
hf download Maxwell-Jia/AIME_2024 aime_2024_problems.parquet --repo-type dataset \
  --revision 8d88b2876a82a080e2f172cc9b25d0d9d2cb4792 --local-dir "$GSPO_WORK/data"
```

The filter keeps the original Boba prompts in source order. It normalizes problem text for matching, removes exact matches and checks near matches with a Dice threshold of 0.80 over sets of 9-character substrings. The near-match check requires at least 30 distinct substrings.

Run this block to rebuild `train.jsonl` and verify its SHA-256. It replaces that file in the run directory.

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

Of 106,109 rows, the filter excluded 8 exact and 19 near matches to held-out problems, 15,537 duplicates, 688 empty answers and 60 prompts over 1,024 tokens. Expect **89,797** rows.

For the 200-rollout run, return to [Training and checkpoint recovery](README.md#training-and-checkpoint-recovery). Continue below to test checkpoint recovery separately.

## Train and resume

Use a dedicated node with eight A800 80 GB GPUs and about 60 GiB free for two checkpoints.

Use 16 prompts per rollout, 8 samples per prompt, two optimizer updates of 64 responses each and one response per GPU microbatch. The sequence budget of 18,432 includes up to 1,024 prompt tokens and 17,408 generated tokens. Run ten rollouts and save step 10.

```bash
run=$(mktemp -d "$GSPO_WORK/ten-XXXXXX")
"${GSPO_RUN[@]}" "runner.output_dir=$run" \
  runner.max_steps=10 runner.save_interval=10 runner.resume_dir=null
```

After the launcher exits successfully, verify that the actor and data state exist. Launch a separate process in a fresh output directory. `runner.max_steps` counts total rollouts, so 11 runs one more rollout.

```bash
ckpt="$run/gspo-token-math-fsdp/checkpoints/global_step_10"
test -s "$ckpt/data/data.pt" &&
  test -s "$ckpt/actor/dcp_checkpoint/.metadata" &&
  resume=$(mktemp -d "$GSPO_WORK/resume-XXXXXX") &&
  "${GSPO_RUN[@]}" "runner.output_dir=$resume" \
  runner.max_steps=11 runner.save_interval=1 "runner.resume_dir=$ckpt"
```

Look for `Setting global step to 10` followed by `Step limit given by max_steps=11 reached`. The second checkpoint is under `"$resume/gspo-token-math-fsdp/checkpoints/global_step_11"`.

## Observations

| Measurement                           | Ten rollouts | Resumed rollout |
| ------------------------------------- | -----------: | --------------: |
| Responses                             |        1,280 |             128 |
| Updates with nonzero gradient         |      20 / 20 |           2 / 2 |
| Mean clip fraction, first minibatch   |           0% |              0% |
| Mean clip fraction, second minibatch  |       10.94% |          11.77% |
| Adam step across 339 parameter states |           20 |              22 |

RLinf at `b5527871` returns before logging the final rollout to TensorBoard. The stock launcher logs 18 of the first 20 updates and no scalars for the single resumed rollout. Use the log messages and step 11 checkpoint to verify recovery. We also captured metrics in the driver before it returned. All 261 overlapping scalars agreed with TensorBoard within tolerance.

The resumed batch matched all 16 indices from the saved data loader. All 339 model tensors changed between checkpoints. This verifies continued optimization.
