# SONIC

Source: https://github.com/NVlabs/GR00T-WholeBodyControl

Deployable checkpoints:

- `g1/policy.yaml`: normal G1 reference-motion policy.
- `smpl/policy.yaml`: official SMPL-mode policy.

Notes:

- Use `sonic/g1` with regular `npz` or ZMQ G1 motion streams.
- Use `sonic/smpl` only with SMPL motion messages, for example Pico retargeting
  with `--publish-smpl`.
- The SMPL checkpoint needs `smpl/human_joints_info.pkl`.
