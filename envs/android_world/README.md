# AndroidWorld

[中文](README.zh-CN.md)

Replay JSON actions on a dedicated [AndroidWorld](https://github.com/google-research/android_world/tree/55ddaf5edc6f6c25673aed343907d5b9dca66f84) emulator. Each session owns one task and returns its native score. The adapter runs independently of RLinf. Model rollout and training are untested.

## Install

Use an isolated Python 3.11 environment with Git, FFmpeg and the Android SDK. Install the device dependencies from the Hub root:

```bash
python -m pip install -r envs/android_world/requirements.txt
export PYTHONPATH="$PWD/envs/android_world"
```

Recommended: Linux with KVM, Python 3.11 and the API 33 Google APIs image. Clean reproduction on that combination is pending. On Windows with Python 3.11, android_env 1.2.3 keeps the temporary Forwarder APK open during installation; ADB may fail to open it. A previous Windows WHPX replay used an AOSP image and a locally patched dependency. It does not validate the stock installation.

On Windows WHPX with Android 13 AOSP, `test_device_replay` passed with Python 3.12.16 and unmodified `android_env==1.2.3`. This replay-only environment used AndroidWorld source on `PYTHONPATH` and its requirements with `matplotlib==3.6.1` omitted, plus `Pillow` and `PyYAML`. The full install above was not verified on Windows.

Prepare a Pixel 6 AVD named `AndroidWorldAvd` with the Android 13 (API 33) Google APIs image, not Google Play. AndroidWorld needs root access inside the emulator. Set `ANDROID_HOME` or put `adb` and `emulator` on `PATH`. Use a dedicated AVD: setup changes device time, app data and Wi-Fi settings. Run only one session per device.

### Disable input retries before single-step sampling

The standard install does not apply this patch. Stock android-env 1.2.3 can repeat a tap after a lost response. Install `wheel==0.45.1` in the dedicated environment and run these Bash commands from the repository root. The patch limits tokenized `shell input` commands to one controller attempt and keeps read retries.

```bash
patch_file="$PWD/envs/android_world/patches/android-env-1.2.3.patch"
(
  set -e
  cd "$(mktemp -d)"
  python -m pip download --no-deps --only-binary=:all: android-env==1.2.3
  echo '10607529ec73edc9d66fe131b895a3040a4b684fd14486d74fa97f370b5c9110  android_env-1.2.3-py3-none-any.whl' | sha256sum -c -
  python -m wheel unpack android_env-1.2.3-py3-none-any.whl
  git -C android_env-1.2.3 -c core.autocrlf=false apply "$patch_file"
  mv android_env-1.2.3/android_env-1.2.3{,+rlinf.1}.dist-info
  python -m wheel pack android_env-1.2.3
  python -m pip install --no-deps --force-reinstall ./android_env-1.2.3+rlinf.1-py3-none-any.whl
)
```

Restart sampling processes and verify `1.2.3+rlinf.1` with `python -m pip show android-env`. This build has only passed offline fault injection. To roll back, run `python -m pip install --no-deps --force-reinstall android-env===1.2.3` and restart the processes.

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

Offline session tests use the pinned AndroidWorld actions, tasks and protobufs. Install the requirements above; no emulator is needed.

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
