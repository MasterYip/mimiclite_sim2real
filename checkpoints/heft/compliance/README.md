# HEFT Compliance

Source: https://github.com/Axellwppr/motion_tracking/tree/sim2real

Files:

- `policy.yaml`
- `policy.onnx`
- `policy.onnx.data`
- `policy.json`

Deploy notes:

- Normal G1 motion stream policy; use either `npz` or ZMQ motion.
- The compliance flag in the sim2real observation is intentionally hard-coded
  to false for deployment.
