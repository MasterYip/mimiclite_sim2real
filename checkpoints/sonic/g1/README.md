# SONIC G1

Source: https://github.com/NVlabs/GR00T-WholeBodyControl

Files:

- `policy.yaml`
- `policy.onnx`

Deploy notes:

- Uses normal G1 reference motions from `npz` or ZMQ.
- Do not use this checkpoint with SMPL ZMQ messages; use `sonic/smpl` for that.

Example:

```bash
uv run sim2real/rl_policy/tracking.py --robot g1 --policy_config checkpoints/sonic/g1/policy.yaml --inference_backend onnx-cpu --robot_io inline --motion_backend zmq
```
