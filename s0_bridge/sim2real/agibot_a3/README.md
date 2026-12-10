# AgiBot A3 Sim2Real AimRT / iceoryx HAL Bridge (`s0_bridge.sim2real.agibot_a3`)

Adapts a 29-DoF `DeploySparse5` System-0 policy to the AgiBot A3 / A3 Ultra T3.0 HAL topic and joint specification (`aimrt_mujoco_sim_a3/docs/TOPICS.md`).

## Topics & 4-Group Joint Ordering (`hal_order: true`)

| Group | State Topic (500 Hz, iceoryx) | Command Topic (iceoryx) | Axes | Notes |
|---|---|---|---:|---|
| `waist` | `/body_drive/waist_joint_state` | `/body_drive/waist_joint_command` | 3 | `waist_yaw`, `waist_roll`, `waist_pitch` |
| `neck` | `/body_drive/neck_joint_state` | `/body_drive/neck_joint_command` | 2 | `head_yaw`, `head_pitch` — **held at 0.0 rad** |
| `arm` | `/body_drive/arm_joint_state` | `/body_drive/arm_joint_command` | 14 | Left 7 (`shoulder_pitch..wrist_yaw`), then Right 7 |
| `leg` | `/body_drive/leg_joint_state` | `/body_drive/leg_joint_command` | 12 | Left 6 (`hip_pitch..ankle_roll`), then Right 6 |
| `pelvis_imu` | `/body_drive/pelvis_imu/data` | — | — | Quaternion (wxyz) + angular velocity (rad/s) |

## Parallel-Mechanism & MIT Safety Rules

- Every joint command slot (`position`, `velocity`, `effort`, `stiffness`, `damping`) is checked for finiteness and clamped to the per-joint MIT bounds from `a3_t3d0.yaml` (avoiding receiver message rejection).
- For the 6 closed-chain serial slots (`waist_roll_joint`, `waist_pitch_joint`, `left_ankle_pitch_joint`, `left_ankle_roll_joint`, `right_ankle_pitch_joint`, `right_ankle_roll_joint`), `velocity` and feedforward `effort` are strictly forced to `0.0`, with `kp >= 0` and `kd >= 0`, as required by the A3 T3.0 HAL Jacobian converter.
- On shutdown (`Ctrl-C` or tilt limit trip), the bridge immediately sends a zero-stiffness damping command (`kp=0, kd=8.0`).

## Running Against `aimrt_mujoco_sim_a3` or Physical A3

Source the A3 AimRT / ROS 2 message environment, then launch:

```bash
python -m s0_bridge.sim2real.agibot_a3.runner --policy /path/to/a3_sparse5.yaml
```

## Offline Loopback Verification (`--mock`)

Verify the 4-group joint packing, MIT clamping, neck zero-hold, and Pelvis IMU loop without hardware or AimRT middleware:

```bash
python -m s0_bridge.sim2real.agibot_a3.runner --mock --no-zmq --mock-steps 20
```
