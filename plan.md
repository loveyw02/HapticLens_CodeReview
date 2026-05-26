# Posture-Based 7-Actuator Haptic Implementation Plan

## Objective

Extend the current single-channel haptic generation pipeline into a reproducible posture-aware pipeline that maps pose-derived posture/action events to time-varying vibrotactile patterns across exactly seven actuators.

The implementation must preserve the existing single-channel `create_hap_signal()` behavior while adding a separate, testable multi-actuator layer.

## Target Pipeline

```text
PoseAnalysis / PersonTrack
-> posture feature extraction
-> frame-level posture states
-> action event segmentation
-> posture-to-pattern mapping
-> 7-actuator waveform synthesis
-> GUI preview / export / optional device transport
```

## Implementation Principles

- Keep posture classification separate from waveform synthesis.
- Keep actuator layout explicit and fixed at seven channels.
- Use deterministic rule-based posture definitions first.
- Validate numerical shape, finite values, amplitude bounds, and event timing.
- Avoid modifying Quest websocket protocol until the multi-channel signal format is stable.
- Preserve current GUI behavior until the core modules have tests.

## Phase 1: Core Definitions

Files:

- `src/posture_analysis.py`
- `src/haptic_patterns.py`
- `tests/test_posture_haptic_patterns.py`

Tasks:

1. Define posture/action data models.
2. Define fixed seven-actuator layout.
3. Define posture labels and action event representation.
4. Define deterministic pattern specifications.
5. Implement pure waveform synthesis returning shape `(num_samples, 7)`.
6. Add tests for actuator count, output shape, finite values, amplitude bounds, and deterministic behavior.

Deliverable:

```text
create_multichannel_haptic_signal(...) -> np.ndarray[num_samples, 7]
```

## Phase 2: Pose Feature Extraction

Files:

- `src/posture_analysis.py`
- `tests/test_posture_analysis.py`

Tasks:

1. Compute normalized body scale.
2. Compute arm height, arm extension, torso lean, knee angle, and motion magnitude features.
3. Classify frame-level posture labels.
4. Smooth posture states over a short temporal window.
5. Convert posture states into action events.
6. Handle low-confidence or missing keypoints deterministically.

Deliverable:

```text
analyze_posture_timeline(track, body_part_signals, video_fs) -> list[ActionEvent]
```

## Phase 3: GUI Preview Integration

Files:

- `src/gui.py`

Tasks:

1. Add a "Generate 7-Actuator Signals" action after pose analysis.
2. Plot seven actuator channels separately.
3. Show posture/action timeline status.
4. Store generated multi-channel signal in a dedicated state object.
5. Keep existing body-part signal generation intact.

Deliverable:

```text
GUI can preview seven actuator waveforms without changing current single-channel playback.
```

## Phase 4: Export Format

Files:

- `src/gui.py`
- optional `src/haptic_export.py`

Tasks:

1. Export each actuator channel as separate WAV files.
2. Optionally export a multi-channel WAV if downstream tooling supports it.
3. Save a metadata JSON file containing actuator layout, pattern definitions, source video path, video FPS, sample rate, and posture events.

Deliverable:

```text
Reproducible haptic export bundle per video/session.
```

## Phase 5: Device Transport

Files:

- `src/quest_websocket.py`
- companion Quest receiver, if available

Tasks:

1. Confirm whether the downstream haptic device supports seven independent channels.
2. Define an explicit multi-channel binary transport format if needed.
3. Add versioned metadata to transport messages.
4. Preserve backward compatibility with current single-channel PCM transfer.

Deliverable:

```text
Optional seven-channel playback protocol.
```

## Initial Implementation Scope

Start with Phase 1 only:

- Add the fixed actuator and pattern definitions.
- Add multi-channel waveform synthesis from explicit `ActionEvent` inputs.
- Add unit tests for the core synthesis behavior.

This avoids coupling early research logic to GUI state, YOLO runtime behavior, or external device protocols.
