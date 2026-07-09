# HEFT PMG

Source: https://github.com/Axellwppr/motion_tracking/tree/sim2real

Files:

- `policy.yaml`
- `policy.onnx`
- `policy.onnx.data`
- `policy.json`

Deploy notes:

- Normal G1 motion stream policy; use either `npz` or ZMQ motion.
- Real-robot tests showed light chatter but good tracking quality.
