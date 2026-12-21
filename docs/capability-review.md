# Media Engine capability review

Reviewed 2026-12-20. These are candidates for evaluation. Existing behavior in the [README](../README.md) remains the baseline. No release is assigned.

Media Engine owns offline inference and truthful worker capabilities. Keep one device, one loaded identity and one slot per process. Runtime owns durable jobs and the caller selects models.

## Work list

- [ ] **1. Backend parity** Record capability differences for reference, owned Python and native workers. Exercise each new feature against an older protocol minor and reject unsupported fields.

- [ ] **2. Conditioning** Verify masks, image references, region edits and upscaling per backend. Evaluate style and character references with fixed seeds and controlled changes to a single input.

- [ ] **3. Video** Evaluate clip extension, keyframes, camera direction, existing-footage edits, native audio and lip sync. Verify frame count, timing and cancellation with a real bundle before advertising support.

- [ ] **4. Audio** Evaluate separation into stems, section edits, tempo and instrument controls, MIDI and local speech synthesis. Preserve untouched regions and report sample rate and duration.

- [ ] **5. Live music** Prototype Magenta RealTime 3 only on supported devices. Measure round-trip latency, underruns, interruption and end-of-session cleanup with no cross-session audio.

- [ ] **6. Specialists** Assess local transcription, alignment, segmentation and visual grounding only where a worker can implement the typed media operation. Return time spans or coordinates and confidence where available.

- [ ] **7. Provenance** Return actual build, bundle digest, seed, effective controls and output hashes. Test reproducibility within a declared tolerance and distinguish fixture, CPU and real-device evidence.

## Closing an item

Record the tested version, environment, evidence link and result for each item. Mark it verified, proposed, deferred or declined with a reason. Split implementation work into focused issues. Recheck affected results when a dependency or contract changes.
