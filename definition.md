# Posture to Haptic Signal Definition

## Conceptual Separation

`Posture` is a body state observed in one frame or a short temporal window.

`Action` is a temporally bounded event inferred from posture changes or motion magnitude.

`Haptic pattern` is a deterministic rule that converts an action event into one or more actuator waveforms.

The haptic pipeline must not connect raw pose or raw sensor values directly to actuator output. The intended structure is:

```text
Raw pose keypoints
-> feature extraction
-> posture classification
-> action event segmentation
-> pattern selection
-> actuator waveform synthesis
```

## Seven-Actuator Layout

The system defines exactly seven actuator channels:

| Channel | Actuator ID | Body location | Related pose parts |
| --- | --- | --- | --- |
| 0 | `head_or_neck` | Head or neck | `head` |
| 1 | `upper_torso_center` | Upper torso | `upper_torso`, `left_upper_arm`, `right_upper_arm` |
| 2 | `lower_torso_center` | Lower torso | `lower_torso`, `left_leg`, `right_leg` |
| 3 | `left_arm` | Left arm | `left_upper_arm`, `left_forearm` |
| 4 | `right_arm` | Right arm | `right_upper_arm`, `right_forearm` |
| 5 | `left_leg` | Left leg | `left_leg` |
| 6 | `right_leg` | Right leg | `right_leg` |

All multi-channel haptic signals use shape:

```text
(num_samples, 7)
```

## Initial Posture Labels

The initial implementation should support:

- `neutral`
- `left_arm_raised`
- `right_arm_raised`
- `both_arms_raised`
- `left_arm_extended`
- `right_arm_extended`
- `torso_lean_left`
- `torso_lean_right`
- `crouch_or_squat`
- `left_leg_lifted`
- `right_leg_lifted`
- `jump_like_motion`
- `fast_upper_body_motion`
- `low_confidence_unknown`

## Posture Feature Definitions

### Body Scale

Distances must be normalized by body scale:

```text
shoulder_width = distance(left_shoulder, right_shoulder)
hip_width = distance(left_hip, right_hip)
torso_height = distance(mid_shoulder, mid_hip)
body_scale = max(shoulder_width, hip_width, torso_height, epsilon)
```

### Arm Raised

Video coordinates use smaller `y` values for higher image positions.

```text
left_arm_raised =
    left_wrist.y < left_shoulder.y - 0.15 * body_scale

right_arm_raised =
    right_wrist.y < right_shoulder.y - 0.15 * body_scale
```

### Arm Extended

```text
left_arm_extended =
    abs(left_wrist.x - left_shoulder.x) / body_scale > 0.65
    and abs(left_wrist.y - left_shoulder.y) / body_scale < 0.45

right_arm_extended =
    abs(right_wrist.x - right_shoulder.x) / body_scale > 0.65
    and abs(right_wrist.y - right_shoulder.y) / body_scale < 0.45
```

### Torso Lean

```text
torso_vector = mid_shoulder - mid_hip
torso_lean_x = torso_vector.x / max(abs(torso_vector.y), epsilon)

torso_lean_left = torso_lean_x < -0.25
torso_lean_right = torso_lean_x > 0.25
```

Left/right interpretation can depend on camera mirroring and must be configurable before user-facing experiments.

### Crouch or Squat

The preferred rule uses knee angle:

```text
left_knee_angle = angle(left_hip, left_knee, left_ankle)
right_knee_angle = angle(right_hip, right_knee, right_ankle)

crouch_or_squat = mean_knee_angle < 135 degrees
```

### Motion Magnitude

Action magnitude should combine video motion energy and keypoint velocity when both are available:

```text
action_magnitude =
    0.6 * normalized_body_part_motion_signal
    + 0.4 * normalized_keypoint_velocity
```

Magnitude must be clamped to `[0.0, 1.0]`.

## Action Event Representation

Each haptic-triggering event should be represented as:

```text
ActionEvent
- label
- start_time_sec
- end_time_sec
- magnitude
- confidence
- target_body_parts
```

Frame-level posture labels should be smoothed before action events are created.

Recommended temporal constants:

```text
smoothing_window_sec = 0.20 to 0.35
minimum_event_duration_sec = 0.15
merge_gap_sec = 0.10
```

## Haptic Pattern Parameters

Each haptic pattern is defined by:

```text
HapticPattern
- pattern_id
- target actuator IDs
- envelope type
- carrier frequency
- amplitude range
- duration policy
- actuator timing offsets
- repeat parameters
- mixing priority
```

Supported envelope types:

- `continuous`
- `pulse`
- `attack_decay`
- `ramp_up`
- `sweep`
- `silence`

## Magnitude to Amplitude Mapping

The recommended perceptual mapping is:

```text
amplitude = min_amplitude + (max_amplitude - min_amplitude) * magnitude ** gamma
```

Initial values:

```text
min_amplitude = 0.10
max_amplitude = 0.85
gamma = 0.65
```

Final waveform values must be bounded to `[-1.0, 1.0]`.

## Posture to Pattern Mapping

### `neutral`

- Target: none
- Pattern: `silence`
- Rationale: prevent unnecessary stimulation

### `left_arm_raised`

- Target: `left_arm`, `upper_torso_center`
- Pattern: `ramp_up`
- Frequency: 180 to 220 Hz
- Amplitude: magnitude-scaled
- Timing: `left_arm` at event start, `upper_torso_center` delayed by 0.04 sec

### `right_arm_raised`

- Target: `right_arm`, `upper_torso_center`
- Pattern: `ramp_up`
- Frequency: 180 to 220 Hz
- Amplitude: magnitude-scaled
- Timing: `right_arm` at event start, `upper_torso_center` delayed by 0.04 sec

### `both_arms_raised`

- Target: `left_arm`, `right_arm`, `upper_torso_center`
- Pattern: `pulse`
- Frequency: 200 to 240 Hz
- Pulse width: 0.10 sec
- Pulse interval: 0.20 sec
- Rationale: symmetric posture should produce symmetric stimulation

### `left_arm_extended`

- Target: `upper_torso_center`, `left_arm`
- Pattern: `sweep`
- Frequency: 190 to 230 Hz
- Timing: `upper_torso_center` at event start, `left_arm` delayed by 0.08 sec
- Rationale: represent outward extension from torso to arm

### `right_arm_extended`

- Target: `upper_torso_center`, `right_arm`
- Pattern: `sweep`
- Frequency: 190 to 230 Hz
- Timing: `upper_torso_center` at event start, `right_arm` delayed by 0.08 sec

### `torso_lean_left`

- Target: `upper_torso_center`, `lower_torso_center`, `left_leg`
- Pattern: `sweep`
- Frequency: 170 to 210 Hz
- Timing: torso to lower body with 0.04 sec offsets
- Rationale: represent leftward weight transfer

### `torso_lean_right`

- Target: `upper_torso_center`, `lower_torso_center`, `right_leg`
- Pattern: `sweep`
- Frequency: 170 to 210 Hz
- Timing: torso to lower body with 0.04 sec offsets

### `crouch_or_squat`

- Target: `lower_torso_center`, `left_leg`, `right_leg`
- Pattern: `continuous`
- Frequency: 160 to 200 Hz
- Timing: lower torso first, legs delayed by 0.05 sec
- Rationale: represent lower-body load and downward posture

### `left_leg_lifted`

- Target: `left_leg`, `lower_torso_center`
- Pattern: `pulse`
- Frequency: 190 to 230 Hz
- Pulse width: 0.08 sec
- Pulse interval: 0.18 sec

### `right_leg_lifted`

- Target: `right_leg`, `lower_torso_center`
- Pattern: `pulse`
- Frequency: 190 to 230 Hz
- Pulse width: 0.08 sec
- Pulse interval: 0.18 sec

### `jump_like_motion`

- Target: `left_leg`, `right_leg`, `lower_torso_center`
- Pattern: `attack_decay`
- Frequency: 220 to 260 Hz
- Duration: 0.25 sec
- Rationale: represent impact or landing with short burst

### `fast_upper_body_motion`

- Target: `upper_torso_center`, `left_arm`, `right_arm`
- Pattern: `pulse`
- Frequency: 210 to 250 Hz
- Rationale: represent upper body motion energy when exact posture label is less reliable

## Mixing Rule

Multiple events can overlap. The initial mixing policy is:

```text
1. Generate each event pattern independently.
2. Sum event signals per actuator.
3. If peak amplitude exceeds 1.0, scale the full multi-channel signal by that peak.
4. Clip final output to [-1.0, 1.0] as a final numerical guard.
```

Normalization and clipping should be logged when integrated into GUI or batch export.
