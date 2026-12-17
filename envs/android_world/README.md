# AndroidWorld

[中文](README.zh-CN.md)

Replay JSON actions on a dedicated [AndroidWorld](https://github.com/google-research/android_world/tree/55ddaf5edc6f6c25673aed343907d5b9dca66f84) emulator. Each session owns one task and returns its native score. The adapter runs independently of RLinf. Model rollout and training are untested.

## Install

Use an isolated Python 3.11 environment with Git, FFmpeg and the Android SDK. Install the device dependencies from the Hub root:

```bash
python -m pip install -r envs/android_world/requirements.txt
export PYTHONPATH="$PWD/envs/android_world"
```

Prepare a Pixel 6 AVD named `AndroidWorldAvd` with the Android 13 (API 33) Google APIs image, not Google Play. AndroidWorld needs root access inside the emulator. Set `ANDROID_HOME` or put `adb` and `emulator` on `PATH`. Use a dedicated AVD: setup changes device time, app data and Wi-Fi settings. Run only one session per device.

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

## Verification

For offline tests, only `pytest`, `numpy` and `PyYAML` are required. The upstream action check skips if AndroidWorld is missing.

```bash
PYTHONPATH="$PWD/envs/android_world" python -m pytest -q -rs envs/android_world/tests
```

Run the device test separately on a booted, English-language API 33 emulator with gRPC enabled. It checks that waiting scores zero, turns Wi-Fi on through Settings for a score of one, then runs the CLI in a fresh episode to check that the score returns to zero.

```bash
ANDROID_WORLD_DEVICE_TEST=1 python -m pytest -q -rs envs/android_world/tests/test_launcher.py::test_device_replay
```
