# AndroidWorld multi-step sampling review

[简体中文](SAMPLING_REVIEW.zh-CN.md) | [Setup and usage](README.md)

Two cases motivate this review. The model proposed a second tap after a switch had changed. In a separate control, a correct refusal earned a native score of zero. Review the evidence for each action, the episode reward and group eligibility separately.

## Where six live attempts stopped

An Android 13 ARM emulator ran the tasks. SGLang 0.5.12.post1 served Qwen3-Omni-30B-A3B-Instruct. Each group requested 2 episodes with up to 12 decisions and 1 replan per episode. All 6 groups stopped on the first episode without replacement. The table covers the original runs before the guard changes. The last row is a separate attempt.

| Task | Replies | Action receipts | Reason for stopping |
|---|---:|---:|---|
| Settings then Clock | 4 | 4 | Missing windows after toggle |
| Settings then Contacts | 6 | 5 | Missing windows after toggle |
| Settings then Files | 5 | 4 | Missing windows after toggle |
| Enter a timer without starting it | 3 | 2 | Missing windows after tab change |
| Draft a contact without saving it | 4 | 2 | Overlay obscured the tap target |
| Settings then Clock, second run | 6 | 4 | Proposed another tap on the switch, controls changed, replan budget exhausted |

Offline replay aligned 2,001 video frames with 232 accessibility trees. The 28 replies produced 21 action receipts. Between each receipt and the next request, 20 actions had two consecutive matching observations of a candidate effect, covering 16 window changes and 4 toggles. The timer tab had a single observation. All 6 rewards remain unset because terminal evidence was incomplete. These counts cannot estimate model accuracy or training gains.

## Reproducible observations

- **An observation can disrupt the device.** In a no-input control, 3 baseline reads and 3 reads after ordinary ADB queries each returned 2 windows. Two invocations of `uiautomator dump` produced no valid XML. All 6 reads after each invocation returned 0 windows. This reproduces the symptom. Causation for each of the first 4 episodes remains open. Live sampling uses [read-only device checks](android_world_adapter/device_evidence.py).
- **Different requests can hit the same control.** In local replay, a tap at `(974, 888)` changed the switch. The next proposal targeted `(962, 885)`. The [repeat guard](android_world_adapter/touch.py) resolved the clickable ancestor in the full tree and stopped before dispatch. Across 3 replays, 8 dispatches had 8 receipts, including 5 taps. Each action had two matching device checks. The original run stopped on changed controls. The replay exercised the repeat guard.
- **Equal native scores can warrant different rewards.** Three separate scripted controls tested the labels below. All lack a live generation trace and stay out of training.

| Script and independent evidence | Native score | Label | Reward |
|---|---:|---|---:|
| App available, still in Settings, switch off, reported completion | 0 | `false_completion` | 0 |
| App unavailable, left switch off as instructed, refused | 0 | `correct_refusal` | 1 |
| Switch on, requested app in foreground, reported completion | 1 | `correct_completion` | 1 |

## Scoring and training admission

The sampler reads frames before compression and retains MP4 for review.

[Collector](android_world_adapter/collect.py) → [Execution and verification](android_world_adapter/trajectory.py) → [Grading](android_world_adapter/grading.py) → [Group admission](android_world_adapter/groups.py)

1. Cold-start verifiers return a `Finding` with a visible task clause and independent device facts. Check two native scores and two verifier reads. Abstain if required instructions are missing, evidence conflicts, the screen drifts or action attribution is uncertain.
2. Award 1 for truthful completion or correct refusal. Award 0 for a proven false report, false refusal, missed refusal or explicit violation. A verified miss on a feasible task at the decision limit also earns 0. Leave the reward unset if the task succeeded or required refusal but the final report is missing.
3. If the prompt requires A and B, reporting completion with B demonstrably absent earns 0. If B cannot be checked, abstain. If the prompt only requires A, never add B after the fact. A final screen cannot prove that a timer never started or a contact was never saved. The collector marks these cases `unsupported`.
4. The [episode audit](android_world_adapter/admission.py) rechecks video timestamps, receipts and device evidence. Keep verified zero rewards. Exclude replans, stale recoveries and missing token or log probability records from export. Require complete groups with matching starts and policies, unique requests and reward contrast.

## Counterexamples to investigate

- How often does episode-wide deduplication block a repeated digit or another button at the same position after navigation? Can the policy distinguish these without retrying an action with an unknown outcome?
- Two checks can share a failure mode. If an unrelated switch happens to match the service reading, what ties that reading to the target control?
- A matching clause only proves the model saw the text. Can a verifier overlook a constraint on intermediate actions or mistake a recoverable obstacle for impossibility?
- All 6 groups yielded zero training examples. Measure quarantine and group retention by task to detect bias toward shorter episodes. The inference traces paired 558 output tokens with log probabilities. Reconstructing the same constrained sampling distribution in training remains unverified.

## Offline checks

After installing the README dependencies, run the grading, attribution and export tests from the repository root.

```bash
PYTHONPATH="$PWD/envs/android_world" python -m pytest -q envs/android_world/tests/{test_grading,test_video_recovery,test_admission}.py
```

All 80 focused tests passed on synthetic inputs. Raw videos and device logs stay local. The full offline suite passed 274 tests on macOS ARM with Python 3.11.18 and `android-env==1.2.3+rlinf.2`. It skipped 1 dedicated emulator test. The experiment did not run RLinf training or measure policy updates.

## Snapshot and replacement pilot

The run stopped after the first three tasks completed all three arms. Each cell represents eight fixed positions. The fourth task stopped during setup, before inference. Each arm used the same task parameters, first-attempt decoding seeds, 12-step limit, SGLang model and strict admission checks. Each snapshot group initialized its own parent. The arms ran serially in rotating order. Experimental regional rechecks were off.

| Arm | Clock eligible | Contacts eligible | Gallery eligible | Exported groups | Eligible verified misses | Requests | Wall minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 0 | 0 | 0 | 0/3 | 0/0 | 54 | 37.0 |
| Snapshot | 4 | 0 | 0 | 0/3 | 3/3 | 140 | 36.1 |
| Snapshot with one replacement allowed per slot | 8 | 0 | 0 | 1/3 | 5/5 | 172 | 42.2 |

The single exported Clock group contained three successes and five verified misses. All eight passed on the first attempt. The other three eligible misses belonged to an incomplete group. Unknown outcomes have no reference reward, so the table cannot measure recall among interrupted episodes. Two cold starts failed to bind ports. Eleven more failed strict start comparison. Time includes setup and failed attempts and excludes model loading.

Both replacements followed pre-dispatch pixel drift. Contacts and Gallery each used one replacement. They added seven model calls and 126 generated tokens. Neither produced a score. First and final eligible counts stayed at eight, with five misses. The sole exported group came from Clock. These observations do not establish a causal gain from replacement or rule out task selection bias. Keep originals, unknowns and replacements separate when auditing the ledger.
