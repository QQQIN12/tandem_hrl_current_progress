# Core LFS restore

The actual LFS inventory was recorded in LFS_FILE_LIST.txt. For Phase B/0/1 the restored paths were:

- source/quadruped_arm/quadruped_arm/robots/assets/quadruped_arm_V3_tandem_inertia.usd
- checkpoints/TANDEM_HRL/model_1023.pt
- logs/rsl_rl/maniploco/2026-08-18_09-08-24_wheel_only_signfix_gain8_damp6_teacher_model100/model_25.pt

The standard server-side LFS worker timed out during object transfer. The same GitHub LFS batch endpoint was then used with bounded parallel range transfers for these exact pointer paths. The objects were placed in the repository LFS store, the three files were restored, and git add --renormalize returned the index to the committed pointer representation. No Release archive was downloaded and no independent file hash command was run.

All other LFS paths remain deferred until their owning phase requires them. A pointer in a later-phase path is not treated as a Phase B failure.
