# SONIC SMPL

Source: https://github.com/NVlabs/GR00T-WholeBodyControl

Files:

- `policy.yaml`
- `policy.onnx`
- `human_joints_info.pkl`

Deploy notes:

- Uses `motion_backend: smpl_zmq` and expects SMPL pose messages.
- Pico retarget must publish SMPL with `--publish-smpl`.
- `human_joints_info.pkl` is required for the SONIC canonical SMPL FK path.
- Do not connect this checkpoint to ordinary G1 ZMQ motion messages; use
  `sonic/g1` for that path.

Example:

```bash
uv --project venv/teleop run sim2real/teleop/pico_retarget_pub.py --publish-smpl
uv run sim2real/rl_policy/tracking.py --robot g1 --policy_config checkpoints/sonic/smpl/policy.yaml --inference_backend onnx-cpu --robot_io inline --controller pico
```
