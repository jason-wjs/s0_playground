# Unitree G1 Sim2Real UDP Bridge (`s0_bridge.sim2real.unitree_g1`)

Connects a `DeploySparse5` System-0 policy directly to the existing `g1_sim2real` C++ DDS-UDP bridge using the exact `ULDP` v1 binary UDP protocol (`motion_tracking/sim2real`).

## Protocol & Ports

| Direction | Port | Payload |
|---|---:|---|
| `g1_udp_bridge` -> Python runner | `55001` | `q`, `dq`, `quat_wxyz`, `gyro`, `linacc`, `buttons`, `sticks`, `state_receive_time_ns` |
| Python runner -> `g1_udp_bridge` | `55002` | `q_des`, `qd_des`, `kp`, `kd`, `enable`, `state_receive_time_ns` |
| Upstream Agent <-> Python runner (ZMQ) | `5555` / `5556` | `Sparse5Frame` (PULL) / `AgentFeedback` (PUB) |

> [!IMPORTANT]
> Make sure `bridge_joint_names` in `config.yaml` matches `policy_joint_names` in your `g1_bridge.yaml`. `Sparse5RuntimePolicy` uses `JointMapper` to remap automatically between the exported ONNX policy order and the bridge wire order.

## Running on Hardware

1. Start the C++ DDS-UDP bridge on the G1 network interface (`G1_NET`):
   ```bash
   export G1_NET=eth0
   <path/to/g1_sim2real>/scripts/run_bridge.sh
   ```
2. Launch the System-0 Python runner with an exported `DeploySparse5` policy YAML:
   ```bash
   python -m s0_bridge.sim2real.unitree_g1.runner --policy /path/to/g1_sparse5.yaml
   ```
3. Remote lifecycle:
   - Starts in **ZERO_TORQUE** (`kp=0, kd=0, enable=0`). Press **START** to ramp smoothly (2 s) into **DEFAULT_POSE**.
   - Press **A** to activate the 50 Hz **Sparse5** policy.
   - Press **STOP** or `Ctrl-C` at any time to drop safely into **DAMPING** (`kp=0, kd=8.0`).

## Offline Loopback Verification (`--mock`)

Test the full ULDP v1 packet encode/decode and lifecycle state machine without hardware:

```bash
python -m s0_bridge.sim2real.unitree_g1.runner --mock --no-zmq --mock-steps 20
```
