# HEFT

Source: https://github.com/Axellwppr/motion_tracking/tree/sim2real

Deployable checkpoints:

- `pmg/policy.yaml`
- `pmg/policy.onnx`
- `compliance/policy.yaml`
- `compliance/policy.onnx`

Notes:

- Use `pmg` for the regular HEFT G1 policy.
- Use `compliance` for the compliance checkpoint. The sim2real observation
  hard-codes the compliance flag to false.
- Both checkpoints use the normal G1 motion stream from `npz` or ZMQ.
- Real-robot tests showed light joint chatter but strong overall tracking.

Example:

```bash
uv run sim2real/rl_policy/tracking.py --robot g1 --policy_config checkpoints/heft/pmg/policy.yaml --inference_backend onnx-cpu --robot_io inline --motion_backend zmq
```
