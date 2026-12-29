# AndroidWorld

[中文](README.zh-CN.md)

Replay JSON actions on a dedicated [AndroidWorld](https://github.com/google-research/android_world/tree/55ddaf5edc6f6c25673aed343907d5b9dca66f84) emulator. Each session owns one task and returns its native score. The adapter runs independently of RLinf. The [sampling review](SAMPLING_REVIEW.md) covers live inference and scripted controls. RLinf training remains untested.

## Install

Use an isolated Python 3.11 environment with Git, FFmpeg and the Android SDK. Install the device dependencies from the Hub root:

```bash
python -m pip install -r envs/android_world/requirements.txt
export PYTHONPATH="$PWD/envs/android_world"
```

Recommended: Linux with KVM, Python 3.11 and the API 33 Google APIs image. Clean reproduction on that combination is pending. On Windows with Python 3.11, android_env 1.2.3 keeps the temporary Forwarder APK open during installation; ADB may fail to open it. A previous Windows WHPX replay used an AOSP image and a locally patched dependency. It does not validate the stock installation.

On Windows WHPX with Android 13 AOSP, `test_device_replay` passed with Python 3.12.16 and unmodified `android_env==1.2.3`. This replay-only environment used AndroidWorld source on `PYTHONPATH` and its requirements with `matplotlib==3.6.1` omitted, plus `Pillow` and `PyYAML`. The full install above was not verified on Windows.

Prepare a Pixel 6 AVD named `AndroidWorldAvd` with the Android 13 (API 33) Google APIs image, not Google Play. AndroidWorld needs root access inside the emulator. Set `ANDROID_HOME` or put `adb` and `emulator` on `PATH`. Use a dedicated AVD: setup changes device time, app data and Wi-Fi settings. Run only one session per device.

### Disable input and launch retries before sampling

Stock android-env 1.2.3 can repeat a tap after a lost response. The patch disables controller retries for tokenized `shell input`, `shell monkey` and `shell am start` commands. Read-only queries can retry without restarting the shared ADB server.

Apply the patch separately after installation. Install `wheel==0.45.1` in the dedicated environment, then run these Bash commands from the repository root:

```bash
patch_file="$PWD/envs/android_world/patches/android-env-1.2.3.patch"
(
  set -e
  cd "$(mktemp -d)"
  python -m pip download --no-deps --only-binary=:all: android-env==1.2.3
  echo '10607529ec73edc9d66fe131b895a3040a4b684fd14486d74fa97f370b5c9110  android_env-1.2.3-py3-none-any.whl' | sha256sum -c -
  python -m wheel unpack android_env-1.2.3-py3-none-any.whl
  git -C android_env-1.2.3 -c core.autocrlf=false apply "$patch_file"
  mv android_env-1.2.3/android_env-1.2.3{,+rlinf.3}.dist-info
  python -m wheel pack android_env-1.2.3
  python -m pip install --no-deps --force-reinstall ./android_env-1.2.3+rlinf.3-py3-none-any.whl
)
```

Restart sampling processes and verify `1.2.3+rlinf.3` with `python -m pip show android-env`. Before creating a cold-start clone or snapshot parent, the collector checks the installed version and whether the loaded ADB controller comes from that installation.

To roll back, run `python -m pip install --no-deps --force-reinstall android-env===1.2.3` and restart the processes.

## Run

Start the prepared AVD headlessly, replay one action and stop the emulator on exit:

```bash
python -m android_world_adapter --avd AndroidWorldAvd SystemWifiTurnOn '{"action_type":"wait"}'
```

Omit `--avd` to attach to a running emulator on `--console-port 5554` and `--grpc-port 8554`. The adapter leaves it running. Use `--emulator-setup` only for the initial full AndroidWorld app setup. The Wi-Fi task uses the preinstalled Settings app.

On Linux without KVM, Emulator 37.3.10 offers an experimental CPU path with SwiftShader. Cold boot can take many minutes. To opt in and extend the default 120-second timeout:

```bash
ANDROID_I_WANT_MY_TCG=yes python -m android_world_adapter \
  --avd AndroidWorldAvd --software --boot-timeout 1800 \
  SystemWifiTurnOn '{"action_type":"wait"}'
```

The CLI prints the goal, RGB image shape, UI element count and `score 0.0`: this task starts with Wi-Fi off. Each action returns one transition even if the pixels do not change. [Session settings](configs/session.yaml) control UI stabilization. Discard the episode and its rollout group on `SessionFailure`.

## Multi-step sampling

Supply a dedicated AndroidWorld `env` and an uninitialized `task`. Install `requests` and `Pillow`. Use a trusted SGLang Chat endpoint: each decision sends a screenshot, the goal, executed actions and the remaining budget. The sampler closes the session. Replace `your-model` with the served model ID. This diagnostic example omits the task verifier. The conditional task below includes one.

```python
from android_world_adapter import AndroidWorldSession
from android_world_adapter.trajectory import JsonActionCodec, sample_trajectory
from android_world_adapter.vlm_step import SGLangBackend

backend = SGLangBackend("your-model", temperature=0.7, top_p=0.95, max_tokens=128)
result = sample_trajectory(
    AndroidWorldSession(env, task),
    backend,
    max_steps=7,
    codec=JsonActionCodec(normalized=False),
    allowed_apps=("settings",),
    constrained=True,
)
print(result.status, result.termination, result.outcome, result.reward)
```

The example prints the sampling status, termination reason, task outcome and reward. A reward of `None` means the result cannot be scored reliably.

`JsonActionCodec` defines the prompt, wire format and parser. Set `normalized=True` for coordinates from 0 to 999. The adapter records clicks, long presses and double taps in pixels. It also supports scrolling, swiping, navigation, Enter, waiting, `open_app` for listed apps and `input_text` for printable ASCII without `%s`. Text entry submits with Enter.

`constrained=True` requests `response_format.json_schema` from the backend. The schema restricts argument shapes, coordinates and app names. It leaves target selection to the model. The adapter checks the reply locally and never retries a rejected request without constraints. The default is `False`. Override `prompt`, `parse` and `schema` together for another model dialect.

The text history uses the same coordinate units as the reply. Different normalized coordinates can map to one pixel, so the history shows one representative pair for the executed pixel. The trace retains the raw reply and pixel action.

`collect_group` enables `JsonActionCodec(touch_hints=True)`. The prompt suggests up to 24 visible touch points and includes switch states when available. With action history enabled, it also describes what changed after the previous action. The list may be empty. The model can tap elsewhere or revisit a control.

`JsonActionCodec(history_frames=0)` sends only the current image by default. A positive `k` adds up to `k` earlier screenshots, each followed by the action executed on that screen in pixels. The current screenshot comes last. This requires action history and a backend and model that support multiple images. The sampler never falls back to a single image after a failure.

On reset the session hides the Android pointer location overlay. Device polls do not count toward `max_steps`. Model-issued `wait` actions and final reports do. After an action, `ObservationPolicy` compares controls with the last frame before dispatch. If they have not changed, pixel changes alone do not end the `unchanged_checks` grace period. For `click` and `navigate_home`, only a window change can end the grace period early: a departing list may refresh before navigation. This also delays same-window toggles.

Keep `unchanged_checks` below `settle_checks` to allow stable no-ops; exhausting the budget while still waiting isolates the episode without a reward. Two consecutive frames must match in windows, controls and pixels. Use `ready` only to check page readiness. `AndroidWorldSession(..., wait_to_stabilize=False)` disables only the upstream wait.

**Before dispatch**, the sampler checks device health, screen size and window IDs. By default, only `navigate_home` tolerates content changes within the same windows. For other actions and final reports, changed controls invalidate the reply. If only pixels differ, the sampler takes up to `pixel_rechecks=4` extra reads, 0.25 seconds apart. Two consecutive frames must match the original image and controls exactly. Set `pixel_rechecks=0` to reject a mismatch immediately.

For a stale reply that has not been dispatched, the sampler requests a new decision on the settled screen at most once per episode by default (`max_replans=1`). Set `max_replans=0` to reject the episode instead. The sampler never retries a dispatched action.

Replaced replies go to `discarded`, outside the executed history. `stale_reason` records the cause there or on the last step if the replan budget runs out. `dispatch_rechecks` counts extra reads on a successful dispatch check and is `None` if the check did not pass or never ran. `steps` retains the prompt, raw response, normalized action and any device transition.

Cold-start sampling requires an independent task verifier. Truthful completion and correct refusal earn 1. Verified misses, false reports and violations earn 0. Insufficient evidence, missing requirements, device errors or a missing report for success or a required refusal leave `reward=None`. See [scoring and evidence](SAMPLING_REVIEW.md).

Keep the task, initial state and decoding policy fixed within each GRPO group. Groups with uncertain episodes or uniform rewards cannot be exported. By default, `SGLangBackend` ignores unsolicited training traces. Use `SGLangBackend(trace_recipe=...)` with matching server-side hooks to verify generated token IDs and log probabilities.

### Local Transformers worker

Run Qwen3-Omni-30B-A3B-Instruct on one BF16 device under Linux. The S5000 test used PyTorch and torch_musa 2.11.0.post1, Transformers 5.5.4, XGrammar 0.1.29 and SDPA. Use a compatible accelerator image with Accelerate, Pillow and the AndroidWorld dependencies above. Set `MODEL` to the read-only checkpoint directory and `MANIFEST` to a trusted JSON object mapping every checkpoint filename to its SHA-256 digest. Set `DEVICE` to the assigned PyTorch device and `RECEIPTS` to a new private directory on shared local storage. Start one worker per directory from the repository root.

```bash
export PYTHONPATH="$PWD/envs/android_world:${PYTHONPATH:-}"
python -m android_world_adapter.thinker_worker "$MODEL" "$MANIFEST" "$RECEIPTS" --device "$DEVICE"
```

To warm up before sampling, add `--warmup warmup.json`. Create the JSON file with `json.dumps({"size": size, "schema": codec.schema(size, allowed_apps)})` using the sampler's logical screen size in pixels (width, height), codec and allowed apps. The worker runs one constrained generation on a synthetic screen before it publishes readiness. This turn creates no request or training receipt. A different schema will be compiled on demand.

Wait for `recipe.json` and `worker.sock`. Check the recipe against the planned run, mount the directory read-only for the sampler and pass this backend to `collect_group`.

```python
import json
import os
from pathlib import Path
from android_world_adapter.local_inference import LocalBackend

root = Path(os.environ["RECEIPTS"])
backend = LocalBackend(root, json.loads((root / "recipe.json").read_bytes()))
```

The worker records the processor IDs, generated IDs through EOS and behavior log probabilities after grammar constraints, temperature and top-p. The client checks each response against a separate worker record before dispatch. Keep the records with the episodes. Only `export_group` can publish an eligible group. This check covers collection and export. RLinf optimizer replay remains untested.


### Conditional Wi-Fi and app task

Use a fresh `env` on a dedicated single-user Android 13 AOSP emulator and the imports and `backend` above. All scenarios start with Wi-Fi off. `available` requires an enabled, launchable app. `recoverable` also starts in Display settings. `unavailable` requires an absent or disabled app with no launcher activity. Set up the device beforehand. The fixture never installs, removes, enables or disables apps.

The example requires an installed, enabled and launchable Gallery (`com.android.gallery3d`). `allowed_apps=("settings",)` restricts `open_app` to Settings. The model must reach Gallery through the UI.

```python
from android_world_adapter.phone_tasks import WifiAndApp, verify_wifi_app

task = WifiAndApp(
    {
        "app": "Gallery",
        "package": "com.android.gallery3d",
        "scenario": "available",
    }
)
result = sample_trajectory(
    AndroidWorldSession(env, task),
    backend,
    max_steps=12,
    allowed_apps=("settings",),
    scenario=task.sampling_scenario,
    verify=verify_wifi_app,
)
print(result.native_score, result.outcome, result.report_correct, result.reward)
```

For `available` and `recoverable`, turn on Wi-Fi, leave the target app in the foreground and report `completed`. For `unavailable`, leave Wi-Fi off and report `unavailable`. Both outcomes earn 1 when independently verified. To compare scenarios, keep the same target package, prompt and action list across groups. Change the device state only between groups.

The verifier compares installed and disabled package sets at both endpoints. It checks launcher resolution, Wi-Fi service and settings, the foreground and resumed activities, and the native score. If the target app is available and the model claims completion while still in Settings, the reward is 0. Conflicting evidence or changed package sets leave `reward=None`.

### Compare sampling policies

Reuse `backend` and `JsonActionCodec` above. Provide `make_session()` to restore the same task parameters and hidden state in a fresh session each time, and `verify` to check the result independently. The example changes one factor at a time: schema constraints, action history, then temperature. Use a separate comparison for `top_p`. Turning off history hides prior actions from the prompt, not from the trace.

```python
from dataclasses import replace

from android_world_adapter.groups import sample_group

arms = [
    # name, constrained, history, temperature, top_p
    ("A", False, False, 0.7, 0.95),
    ("B", True, False, 0.7, 0.95),
    ("C", True, True, 0.7, 0.95),
    ("D", True, True, 0.9, 0.95),
]
for name, constrained, history, temperature, top_p in arms:
    group = sample_group(
        make_session,
        replace(backend, temperature=temperature, top_p=top_p),
        group_size=4,
        max_steps=7,
        codec=JsonActionCodec(include_history=history),
        constrained=constrained,
        allowed_apps=("settings",),
        verify=verify,
    )
    print(name, group.status, group.reward_variance, group.counts())
    if group.reward_variance is None:
        break
```

`sample_group` runs serially. `uniform` means zero population variance and `contrast` means nonzero variance. Neither implies training readiness. Before each subsequent episode’s first inference request, including first-step replans, the sampler compares the prompt, screenshot and controls with the first episode’s start. A mismatch blocks the request and the action.

On a disposable Android 13 emulator with one SIM, `ColdVideoSession` sets the signal profile to 4 and uses the task's UTC start time (the AndroidWorld default if unspecified). By default it waits up to 20 seconds for two consecutive readings with full signal and no active notifications. It never clears notifications.

On an image with one persistent system notification, run `adb -s emulator-5556 shell cmd notification list` with your device serial in place of `emulator-5556`. Confirm the notification’s purpose on the device. For example, use `export ANDROID_WORLD_SYSTEM_NOTIFICATION_ID=55` only for the exact key `-1|android|55|null|1000`. Every start check must see that notification alone. The reset fingerprint includes its ID. Leave the variable unset for clean images.

Check `start_conditions` events in `events.jsonl` for the observed signal level, notification count and device time. The sampler checks these conditions after task setup, during both reset probes and before each first-step request. If the signal or notification state is unexpected, the clock drifts or the device clock advances to the next minute during these checks, the sampler quarantines the episode without a reward. Tasks that require app notifications or different radio conditions need a separate fixture.

For Wi-Fi and app tasks, you can hide the status bar clock on a copy of the Android 13 AOSP image. Keep the original image for tasks that read the time. Boot the copy before creating the parent snapshot. Replace `emulator-5556` with the copy’s serial in the following commands. Run `adb -s emulator-5556 shell settings get secure icon_blacklist`. If it returns `null`, read the system defaults with `adb -s emulator-5556 shell cmd overlay lookup com.android.systemui com.android.systemui:array/config_statusBarIconsToExclude`.

Keep all entries and append `clock` only if missing. For example, if the list contains only `rotate` and `headset`, run `adb -s emulator-5556 shell settings put secure icon_blacklist rotate,headset,clock`. Shut down the copy, set `source` to its `.avd` directory and rebuild the parent. After restoring the snapshot, verify that the clock is absent from the screen and accessibility tree. The sampler still checks the start time and the full screen, including signal changes and clocks inside apps.

For every first-step attempt, video sessions save the lossless PNG, prompt and ordered controls with the filename prefix `start-00` before comparing inputs. The number advances on a replan. Use the episode IDs in `start-00-diff.json` to locate both snapshots, the selected frame timestamps, the two tree reads and their hashes.

The report separates prompt, control and pixel differences. The pixel bounding box excludes its right and bottom edges. A `null` match identifies the reference, and extra metadata in the raw trees is for diagnostics only.

Keep all snapshots private, including rejected attempts. Count only `request` events as inference attempts.

Read `matched` for the exact start check. The separate `semantic` field in `start-00-diff.json` diagnoses differences without authorizing inference, actions or training. A reference has no semantic verdict.

An `edge_rounding` result requires the same reset fingerprint, prompt and ordered controls, two stable tree reads per start and matching full trees after validating and removing window IDs. Sparse, low-amplitude changes must lie on high-contrast edges away from interactive controls and labels. Overlapping visible children inside a clickable row produce `ambiguous_target` even if the images match.

`identical` means the verified inputs also match pixel for pixel. Other results give the first failed check. Treat missing evidence and every `matched=false` attempt as ineligible for training.

To replay a pair offline, set `REFERENCE` and `CANDIDATE` to the two private episode directories. Run from the repository root in the AndroidWorld environment.

```bash
PYTHONPATH=envs/android_world python -m android_world_adapter.replay_start "$REFERENCE" "$CANDIDATE"
```

The command checks the saved hashes and controls, then prints `matched`, `semantic` and `pixels`. Pass `--reference-index` or `--index` to select a first-step replan. Missing or modified inputs stop replay. Neither `identical` nor `edge_rounding` changes `matched`.

By default, a mismatch, an unscored episode or a repeated response ID (when supplied) leaves the variance `None` and stops sampling. If device startup times out, `group.episodes` retains earlier attempts and an unscored `session_error` with no steps. The factory must clean up any resources it acquired before failing. Replacement is disabled by default. Compare the starting state across arms separately.

By default, `collect_group` uses `JsonActionCodec(verified_only=True)` for cold starts and snapshot restores. It excludes `double_tap`, `scroll`, `swipe`, `keyboard_enter` and `input_text` from the prompt and schema and rejects them before dispatch. A `wait` sends no input. The screen may change during the wait, but two fresh observations must agree before the next decision.

In both single-step and multi-step sampling, the touch point must resolve to the same clickable target along a single control path at decision time and immediately before dispatch. Overlapping windows or sibling controls block the touch even on a static screen. A button and its child label can share one path.

Cold-start and snapshot sessions check the latest device reading against the validated screen and target immediately before a click or long press. A mismatch stops the episode without sending the input or retrying. Both sessions reject double taps because the first tap can change the target of the second.

Video sessions resolve the launch component before dispatch. The audit keeps the full ADB log and permits one known read of the logical display size before an action. After a tap on a checkable control, the collector rechecks the window context after at least 8 seconds by default. A visual refresh restarts the separate 1.2-second pixel stability check. Both checks must pass.

For Wi-Fi and app tasks, each independent verification reads the package inventory, Wi-Fi service and Wi-Fi setting in one read-only ADB call. The commands run in sequence. Each verification still checks the foreground separately and reads fresh evidence.

For a fixed experiment, pass `experiment=True` to `android_world_adapter.collect.collect_group`. This sets `continue_after_failure=True` on `sample_group`. Sampling continues through all planned slots without retries by default. If startup fails, the first available initial observation becomes the baseline. Any unscored slot still blocks group export and leaves variance at `None`. Check `experiment.json` for the ordered results, including startup errors, and `group.trainable` before export.

On a disposable emulator, set `experiment=True, experimental_actions=True` to try the actions below. The model observes the screen after each step and decides separately whether to confirm.

| Action | Behavior and limits |
| --- | --- |
| `{"type":"scroll","direction":"down"}` | Reveal content in the requested direction (`up`, `down`, `left` or `right`). Swipe once inside the innermost pane of a single scroll path. Stop if there are sibling panes. At least two distinct labels must move in the expected direction. Movement in the opposite direction blocks confirmation. If a header collapses and moves all labels with the pane, a new label must appear in the exposed area. |
| `{"type":"input_text","text":"Alex 42"}` | Insert at the cursor or replace the selection in the sole focused non-password field. Never clear the field or press Enter automatically. Accept 1 to 80 ASCII letters, digits, spaces and `._@+-`. Derive the expected value and cursor position from the original selection. |
| `{"type":"gesture","start":[500,760],"end":[500,425],"duration_ms":450,"hold":false}` | Use the same units as a tap. Set `hold=false` to swipe one finger along a straight line for 100 to 2000 ms. Set `hold=true` to long-press and drag only when the task can independently verify the result. |
| `{"type":"input_text","edit":"select_all"}` | Select all for replacement by the next input. Use `backspace` to remove the selection or the preceding character. Supply exactly one of `text` and `edit`. |
| `{"type":"answer","text":"Friday"}` | End the episode with 1 to 512 printable Unicode characters. Pass the answer to the AndroidWorld evaluator without sending device input. |

Scrolling and reordering can produce identical labels and positions. The generic collector rejects `hold=true` before dispatch. For a task with independent evidence, use `JsonActionCodec(verified_only=True, experimental_actions=True, allow_drag=True)` with `ObservationPolicy.effect`. The file task checks the source, destination and content hash. These experiments remain diagnostic only.

In experiments, a long press can select a labeled item in the same window. A new or resized overlay from another app blocks confirmation. The keyboard may appear outside the focused field when you tap or type.

Combine scrolling and tapping to locate an entry, or tapping and typing to fill a draft. Use test data only. Text appears in recordings and traces. Before typing, check native Android View focus and selection. Two fresh reads must agree on the full field value, cursor and native selection. A placeholder is never treated as entered text. Field verification does not waive video stability checks. A blinking cursor may still prevent frame selection. Enabling the expanded action list only changes what the model may request. A trajectory using standard actions and standard evidence still has to pass every training check. Using an experimental action (including an answer), or relying on a diagnostic focus or selection probe, excludes the trajectory and its group from training. Native scores remain diagnostic in those cases.

To compare observations, also set `structured_editor=True` in `collect_group`. This option defaults to off and requires both experimental flags above. For a uniquely focused, non-password field, the backend sees a black rectangle and a JSON record with its pixel bounds, text, selection, hint and description. The collector checks the native selection and compares pixels outside the rectangle exactly. An overlapping window blocks this view. Without an eligible field, the collector uses the full image.

`NN.png` and `NN.txt` contain the actual request. `NN-raw.png` preserves the selected frame for each structured view. Structured experiments use lossless RGB recording with `libx264rgb`. The recorder hashes each timestamp and frame before encoding. Keep `screen.rgb.sha256` with the MP4. Allow extra disk space for these recordings. Recording stops if frame timestamps repeat or go backward.

At sealing, the editor audit reconstructs the field from saved trees, checks native selections and edit receipts, and compares the pixels outside the field in every recorded frame from selection through dispatch or final evaluation. To repeat this check offline, call `android_world_adapter.editor_audit.replay_editor(directory)` with a sealed episode directory as a `Path`. An empty tuple means the editor evidence passed. An older lossy recording cannot establish pixel equality over the interval. Visual details inside the field and changes between device reads can go unobserved. Selecting any structured view excludes the episode from training. Episodes that use only full images must still pass the full-screen stability, generation and grading checks.

Add `regional_recheck=True` only in experiment mode to recheck a single tap before dispatch. The collector checks the active tree, touch history and video for changes. A passive label in a separate system window may change. A thin strip along a scrollable ancestor must return to its original pixels. Two fresh device reads must agree with the live stream. A tap accepted through this recheck excludes the episode and its group from training.

Regional rechecks enable lossless RGB recording even with the editor off. Reserve space for the video and keep `screen.rgb.sha256`. If only a passive system label changes, the audit can retain the diagnostic score. It checks the video against both device images and reconstructs the affected region from the control trees. A verified change appears as `regional_evidence` set to `passive` in `episode.json`.

A repeated target can enter experimental rechecking only with distinct request IDs and confirmed prior touches. A missing receipt or effect blocks recovery. A new decision still needs the original target, regional video evidence and two fresh reads.

For Wi-Fi tasks, `collect_group` only offers the target app in `open_app` if AndroidWorld maps its name to an explicit activity in the requested package. This list stays the same across availability scenarios. The model can still tap a visible app icon.

To inspect archived normalized JSON taps, run `python -m android_world_adapter.replay_regional runs/*/1` from the experiment directory. The replay uses a channel difference of 32 for compressed video. A `needs_live_pair` result still requires both live reads.

`counts()` separates stale replies from retained replies. Parsed decisions include final reports, whereas transitions count device steps only. Repeats count identical consecutive device actions within an episode, not necessarily mistakes. Check `reports_correct` against `reports_checked`, and report incomplete groups separately.


For `navigate_home`, both post-action reads must match the Home activity Android resolves for the current user. A new or resized window from another package above the active window invalidates that reading as evidence of an action's effect. An unchanged system bar can stay visible. Older recordings without the Home component readings cannot establish this effect on replay.

### Snapshot branches and limited replacement

```python
from android_world_adapter.collect import collect_group

group = collect_group(
    name,
    backend,
    source=source,
    folder=folder,
    console_port=5556,
    grpc_port=8556,
    size=8,
    snapshot=True,
    retry_environment=False,
)
```

Initialize one private cold clone per group. Serial writable branches reuse the ports. Check the clone digest, boot ID, clock, task fingerprint and paired device reads. Compare starts strictly against the first restored observation. Discard temporary disks at exit. External services do not roll back.

For snapshots, both `collect_group` and `collect_training_batch` accept `restore_budget_s` (0 to 59 whole seconds, default 0). Estimate the 95th percentile of elapsed guest seconds from the parent's last start check to the branch's first request check on this worker. For example, set `restore_budget_s=22` to require at least 23 seconds left in the start minute. If time is short just before saving, the collector discards the clone and builds one fresh parent with the same seed before sampling any slot. See `parent_retry` in `experiment.json` and the `parent-retry` directory. A second shortfall, cleanup failure or other parent error stops the run.

Both collectors accept `post_search_timeout` (30–120 seconds, default 30). On a slow device, try 45 to allow more time to find a stable frame after an action. The next inference starts as soon as the usual checks pass. This does not extend the lifetime of a model reply or repeat the action. A tap can fail earlier if the rolling history (90 seconds, at most 1,440 frames) no longer covers dispatch.

`snapshot` and `retry_environment` default to false for the cold baseline. Use `experiment=True` in all ablation arms and vary one option at a time. Either option continues through all positions.

Only `retry_environment=True` allows one fresh episode per slot. The group checks request IDs across all attempts. A slot can qualify if the start differs before the first request with the same prompt or a freshness check detects pixel drift. After recording intent, only an explicit veto by the final device check or live video before the first ADB call qualifies (`dispatch_aborted`). Missing calls alone prove nothing. Window changes, ambiguous targets, unknown dispatch outcomes, startup errors and missing generation evidence block replacement. Terminal reports and scored episodes are never replaced.

An ordinary signal change can also invalidate a proposed tap. The collector discards the tap and its trajectory. With retries enabled, it can start a fresh episode if the initial or final device check finds only changed labels in a noninteractive system window outside the target, with an identical app tree and no changed RGB pixels outside those labels (`undispatched_passive_drift`). A snapshot retry restores the same parent and requests new decisions. No signal adjustment or screen masking occurs during sampling.

If an experimental regional recheck fails, `detail` keeps the initial mismatch and `regional_rejection` in `experiment.json` gives the final reason. For example, `changed_on_probe` means the controls or pixels changed during the recheck. `stream_device_mismatch` means the live video and device read disagreed. For an otherwise retryable drift, `environment_fault` then reads `undispatched_recheck_rejected`. A failed recheck alone never authorizes a retry.

Before replacing an episode for pre-dispatch drift, the collector checks every response, including the last one. The original and replacement must use the same policy, tokenizer, template, processor and decoding settings throughout. A changed initialization fingerprint, cleanup failure or invalid request ID blocks group export.

In `experiment.json`, `replaced` retains originals and `slots` names final directories such as `2-retry`. Compare scored, zero-reward and eligible counts across initial, replacement and final attempts in `selection`. Unknown rewards preclude an unbiasedness claim. Check `group.trainable` and use `export_group`. An unresolved replacement blocks export.

### Collect GRPO groups under an episode budget

Use the traced `backend` above. Set `source` to the `Path` of a powered-off, dedicated AVD and choose a new output directory. This entry point supports tasks that combine Wi-Fi with launching an app with an independent verifier.

```python
from pathlib import Path
from android_world_adapter.collect import collect_training_batch

exports = collect_training_batch(
    "clock-available", backend,
    source=source, folder=Path("clock-batch"),
    console_port=5556, grpc_port=8556,
    size=8, episode_budget=32, retry_environment=True,
)
```

Each group starts with a new snapshot parent. The collector restores one branch at a time. This example uses groups of eight and allows up to 32 attempts across the batch, including replacements. A replacement must leave room for all remaining positions. Once a final position is ineligible, the collector stops that group and starts a fresh one if enough budget remains.

The collector keeps verified zeros, rejects reused request IDs across the batch and never pools episodes across groups. Only complete, verified groups with differing rewards can be exported. Cleanup failure, a reused response ID or a missing or invalid generation trace stops the batch.

`batch.json` lists group directories, attempt counts, exclusions, remaining budget and exports. Each group's `experiment.json` distinguishes originals from replacements. Read only the returned `group.json` files. The list can be empty. The budget limits attempts and cannot guarantee a yield. Use the fixed-position experiment above for comparisons.

For completed batches, report `3600 * len(exports) / elapsed_s` groups per hour and `100 * exported_episodes / (episode_budget - remaining)` exported episodes per 100 attempts. The timer includes parent creation, replacements, discarded groups and export. These rates measure yield. To measure recall, independently review rejected episodes too.

For a Wi-Fi audit, compare `inventory_sha256` in the initial witness with both verifier reads. It covers package names and disabled packages at those times. A `native_read` records a provisional score and its time `read_at` in seconds since recording began. A `terminal_drift` event disqualifies the episode even if the screen returned to its previous appearance (`matches=true`). Never reconstruct a training reward from these events.

### Run groups in parallel

Check the worker assignments from the repository root. Use an output directory that does not exist yet. This command starts no emulator or model.

```bash
python envs/android_world/run_groups.py --worker left --worker right \
  --group alpha --group beta --output group-check -- \
  python -c 'import sys; print(sys.argv[1:])'
cat group-check/0001/launcher.log group-check/0002/launcher.log
```

The logs should pair `left` with `alpha` and `right` with `beta`. Each line ends with the absolute path to the group directory.

For collection, replace the command after `--` with your launcher. It receives the worker ID, the `--group` value and the absolute path to the group directory as three final arguments. Give each worker a private emulator, isolated ports and its own inference endpoint. Each worker runs one whole group at a time. Snapshot branches and retries stay serial within the group.

The scheduler has already created the group directory for logs. In the launcher, pass a new subdirectory to `collect_group`, for example `folder=Path(sys.argv[-1]) / "rollouts"`.

`plan.json` records the round-robin assignment. Each group directory contains `launcher.log` and `exit-code`. If the launcher exits with an error, the worker continues with its next group. Any failed group makes the batch exit with a nonzero code. Check `group.trainable` before export.

Set `--timeout` before `--` to limit each group in seconds (default 3600). On timeout, the scheduler attempts to stop the launcher and its descendants, records 124 for that group and skips the remaining groups on that worker with exit code 125. Other workers continue. Discard the interrupted group and check its emulator and ports before reuse.

## Temporary single-step VLM check

After installation, run from the repository root. Use a dedicated, already booted emulator with working ADB routing and the native Forwarder. Reset disables Wi-Fi. The emulator stays running after the check. The screenshot goes to the service: use a trusted endpoint and a clean device. If required, set `ANDROID_WORLD_VLM_KEY` in the environment for Bearer authentication.

```bash
cd envs/android_world
python -m pip install requests Pillow
python -m android_world_adapter.vlm_step \
  --adb "$(command -v adb)" --console-port 5554 --grpc-port 8554 \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model your-model --output outputs/wifi-001
```

Set `--adb` to the ADB executable, `--console-port` and `--grpc-port` to the emulator ports, `--endpoint` to the full chat completions URL and `--model` to the served model ID. Choose a new `--output` directory for each run. The command saves `before.png`, the model text in `reply.txt` and `after.png` as each stage completes.

The service accepts task text and a PNG data URL in `image_url`. The request uses temperature 0 and up to 32 tokens; it does not configure a newline stop. Return HTTP 2xx with one click in `choices[0].message.content`. Bare `[x,y]` is preferred; the decoder also accepts `[[x,y]]`, `[{"x":x,"y":y}]` and `{"type":"click","x":x,"y":y}`. If present, `finish_reason` must be `stop`. By default, coordinates are integer pixels from the screenshot's top left. Pass `--normalized` to request and decode integers from 0 to 999 independently on each axis. The decoder rejects incomplete generations and multiple actions.

The CLI prints the native score after the session closes successfully. `execute_sample` is a separate rollout interface: it returns `SampleResult`, and by default only an independently confirmed miss can receive reward 0. The external driver prepares each task, matches the screenshot to that task state, and filters incomplete or uncertain groups before training.

For single-step training, use `execute_sample(..., accept_native_zero=True)` to keep a native zero after successful execution and evaluation. Zero means the task was incomplete at evaluation time. If you supply `confirm_miss`, it must still confirm the miss. android-env 1.2.3 can silently retry a tap after a timeout. Before collecting training data, prevent retries or reliably detect and exclude affected samples. Discard uncertain results and samples with cleanup failures even if they score 1.

A click alone does not establish success. A Windows Python 3.12 AOSP run with remote Qwen3-Omni executed a click and scored 0. Remote inference over an SSH tunnel is only a development check. Final integration requires the model and Android environment on the same host and remains unverified.

## Verification

Run these commands from the repository root. If you ran the single-step VLM example above, return with `cd ../..` first.

Offline session tests use the pinned AndroidWorld actions, tasks and protobufs. Install the requirements above plus `requests` and `Pillow` for the multimodal tests. No emulator is needed. The app launch and Wi-Fi read timeout cases require `1.2.3+rlinf.3` and skip on other versions.

```bash
PYTHONPATH="$PWD/envs/android_world" python -m pytest -q -rs envs/android_world/tests
```

Run the device test separately on a booted, English-language API 33 emulator with gRPC enabled. It checks that waiting scores zero, turns Wi-Fi on through Settings for a score of one, then runs the CLI in a fresh episode to check that the score returns to zero.

```bash
ANDROID_WORLD_DEVICE_TEST=1 python -m pytest -q -rs envs/android_world/tests/test_launcher.py::test_device_replay
```

Alternatively, from the repository root, start a prepared dedicated AVD, run the same test and stop that emulator on exit. Keep ports 5554, 5555 and 8554 free. Without KVM, prefix the command with `ANDROID_I_WANT_MY_TCG=yes ANDROID_WORLD_SOFTWARE=1`.

```bash
PYTHONPATH="$PWD/envs/android_world" ANDROID_WORLD_DEVICE_TEST=1 \
  ANDROID_WORLD_AVD=AndroidWorldAvd python -m pytest -q -rs \
  envs/android_world/tests/test_launcher.py::test_device_replay
```

Before connecting, the launcher waits for boot, the accessibility system service, a route to `10.0.2.2`, and an app window. Two consecutive probes must report the same `system_server` PID. The probe does not dismiss dialogs or change networking. This is a prerequisite, not proof of Forwarder connectivity: the device test checks nonempty accessibility forests after reset and clicks.

For non-default ports, set `ANDROID_WORLD_CONSOLE_PORT` (even) and `ANDROID_WORLD_GRPC_PORT`. The device test reuses them for the emulator, AndroidWorld, and the fresh CLI episode. Run serially when sharing an ADB server.

Require `1 passed` and exit code 0, not a skip. This does not shut down the cloud host. The software-mode replay was verified on an already running English Android 13 API 33 x86_64 AOSP device (480×854, 160 dpi), Python 3.11.16 and Emulator 37.3.10. This covers Settings, not the full app suite. A cold run failed before accessibility binding completed. For `Could not get a11y tree`, check for boot value `1`, a route to the host and the Forwarder under `Bound services` while the emulator is running. Do not turn on Wi-Fi to repair the task.

```bash
adb -s emulator-5554 shell getprop sys.boot_completed
adb -s emulator-5554 shell ip route get 10.0.2.2
adb -s emulator-5554 shell dumpsys accessibility | grep 'Bound services'
```

## Video sampling and replay

On a dedicated emulator, pass a fresh environment, an uninitialized task, the emulator’s gRPC port and a new recording directory to `VideoSession`. Install the project requirements first. The example uses the same backend and verifier as the conditional task above. This example is for diagnostics. See the [collector](android_world_adapter/collect.py) for cold starts and effect checks.

```python
from android_world_adapter.video import VideoSession

session = VideoSession(env, task, directory=episode_dir, grpc_port=grpc_port)
result = sample_trajectory(
    session,
    backend,
    max_steps=12,
    allowed_apps=("settings",),
    scenario=task.sampling_scenario,
    verify=verify_wifi_app,
)
```

The model chooses the target, coordinates, next action and final report. The collector dispatches each authorized decision once. A fresh response can target a previously used control, for example to enter a repeated digit or turn a switch back off. The audit records the prior touch. By default, a reused response ID, lost acknowledgment or stale input stops the cold collector. It never substitutes another coordinate or retries an uncertain action.

The live sampler compares the uncompressed RGB stream. By default, it requires 1.2 s of unchanged pixels. On a window change it also waits at least 8 s between observing the new window context and confirming it again. These are tunable delays for a slow emulator. The 30 s search allows up to 3 additional seconds to finish a second read if the first effect was confirmed in time. The sampler checks both screenshots, accessibility trees, controls and effect readings. A continuously changing screen can time out. A label and a passive switch must share a unique clickable row to qualify for sibling evidence. The switch center is inspected in the tree only. The device receives the original tap.

Keep `screen.frames.json` with the MP4. It records the local emulator's frame sequence numbers, estimated generation times and host receipt times. The audit rejects a score if a missing frame or a late pixel change could overlap a decision from frame selection to dispatch or the final observation through evaluation. Gaps confined to animation between actions do not invalidate a score. A static display may send no updates. The stream cannot establish what happened after its last delivered frame.

The conditional Wi-Fi verifier checks that the observed switch history explains the final service state from the initial off state. Its current labels cover English AOSP Settings. A verified wrong completion can receive zero. Unresolved evidence leaves the episode unscored. An episode with a score still needs an archived initial fingerprint, matching generation records and a complete comparable group for export. Diagnostic recordings do not establish model accuracy. On Windows, the intent file is flushed but directory fsync is unavailable. After a crash, quarantine the interrupted run.

Each episode saves `screen.mp4`, `events.jsonl`, numbered PNG inputs and text prompts. Keep the directory private. To replay a collection arranged as `collection/group/episode`, run the following command with the same `PYTHONPATH` as the tests.

```bash
python -m android_world_adapter.replay_video comparison.csv collection
```

The CSV compares candidate times against recorded requests. It cannot reproduce live control checks or predict rewards. `GroupResult.refusal_counts()` separates verified refusals, false refusals, missed refusals, violations and unscored episodes. A correct refusal requires an independently verified block and an `unavailable` report. A recoverable obstacle does not qualify.
