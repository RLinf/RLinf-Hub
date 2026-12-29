# Android 13 rollout evidence experiment

These diagnostic helpers operate outside admission. Use only on disposable
emulators. Instrumentation can perturb timing. Never merge evidence between
replays, assign a reward from a callback or export the diagnostics as training data.

## Reproduction

1. For a local replay, mix in `FrameWitness, StateReads` before `VideoSession`
   and wrap the existing sampler in `record_system_events(session, destination)`.
   Use a fresh destination, lossless video and the original observation policy.
   `FrameWitness` observes successive pending probes and returns the original
   effect unchanged. No extra actions, policy retries or deadline extensions.
2. To inspect standard Android Views, load `view_probe.js` with Frida 16.7.19
   in the disposable foreground app before a tap. Record messages with the
   process ID and package of the attached process and the payload as `record`.
   Capture Android 13 `atrace` categories `input view` and save `dumpsys input`
   immediately after each dispatch. The recent queue is short and shared.
3. Use `trace_index(text)` and `callback_id(index, history, owner, call, records)`
   from `callback_evidence.py`. Supply only the current episode's records and
   the action's own queue snapshot. Check unique dispatch and receipt from the
   original journal separately. The join is diagnostic. It cannot transport the
   model request ID into Android or cover arbitrary custom event handlers.
4. For a pending step, compare `recorded_pair(directory, events, pair, receipt)`
   with the original selection. A matching pair proves the two captured reads
   agree with the recording. It does not certify a fresh policy observation.
   Use `business_delta` for changes and `business_outcome` with two independent
   terminal state reads and existing goal validators for the observed goal state.
   A blocked goal alone never establishes that the model refused correctly.

## Frozen replay results

The real baseline had 16 attempts across eight two-slot groups. Twelve were
quarantined, four sealed and two eligible. Rechecking reproduced all four
manifests byte for byte. No additional training admissions or usable groups.

Local replay used archived replies, a disposable Android 13 emulator, disabled
system animations and no new model calls. Of 11 distinct positions, 10 had a
recording-matched pair on the last dispatched step in at least one attempt.
One stopped on observation drift. Six reached the original last action in at
least one attempt. Earlier stops cannot establish that the original action ran.

The repeated setting selection was tried twice. The first replay stopped at
step two. The second reached step three with a distinct input ID and callback,
unchanged business state, and matching post-action frames. The goal was already
satisfied. The trajectory lacked a verified terminal response and remained
quarantined. This is an action-level no-op example, not a negative episode.
The replay cannot estimate recall or prospective training yield.

## Continuing a scripted replay

Create one `replay_witness(capture)` per episode and supply it as the optional
`replay_click` argument of `windowed_effect`. The capture function receives the
wire tap and its monotonic dispatch time. Return the recent input queue, trace
text and callback records from that dispatch in this episode. Do not use
another run's proof. Keep scripted replies marked in the journal and exclude
the session with `scripted_replay` before sampling.

An otherwise pending tap needs a unique callback and two matching post-action
business reads in the original activity. The diagnostic verdict records whether
those reads differ from the prior state (`changed`) or agree with it (`no_effect`).
This comparison assigns no causal credit or reward. The ordinary frame selector
must still validate both reads. Extra reads marked `shadow` cannot supply or
invalidate either of the two primary reads in `business_delta`.
The proof file is bound by its digest. The extra `callback_replay` exclusion
prevents training export even when the independent terminal verifier scores
the script. A successful scripted terminal checks the execution path only.

## Shadow navigation checks

For one disposable Android 13 process, prepend `globalThis.traceNavigation = true;`
to the Frida script in step 2. Record one tap per trace. Verify delivery to the
expected process using the input queue and trace as in step 3. Pass only that
tap's ordered payloads and delivered UP ID to `navigation_message`. Inspect the
returned enqueue stack alongside the two independent observations. The helper
tracks a message that removed a queued click. It cannot establish that a click
listener ran, that a particular writer changed application state, or that the
next frame is valid. Keep the helper outside the selector and training audit.

Local scripted comparison on an ARM64 emulator used two sets of six scripts.
Each set covered two three-level directory lookups, two three-tab clock routes,
and the network and display settings pages. The second set used different
folders and stopped an unused accessibility forwarder after a crash in the first
set. We compared both attribution methods on the same 34 steps using PNG samples,
UI trees, focus, protected state and terminal labels. Counting a navigation
message as a candidate raised execution coverage from 21 to 33 steps. Requiring
stable observations and a matching final page left 1 versus 3 complete scripts
out of 12. Both gains came from directory navigation. The scripts used no model
or training export.

A separate Android HandlerThread experiment overwrote a test value while a
tap's main-thread read was pending. All six reads kept the tap ID and saw the
worker's value. The file and clock processes supported this control. The settings
process denied the test component, so its stress results are unknown.
