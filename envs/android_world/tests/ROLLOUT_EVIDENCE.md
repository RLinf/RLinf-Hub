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
