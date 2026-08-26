# Real-grasp reference provenance

The read-only source is
`reference_server_data/zyb_real_grasp_8417524/`.

Files consulted for the current Phase 2 calibration:

- `README_REAL_GRASP.md`
- `scripts/zyb_real_grasp/probe_grasp_calibration.py`
- `source/quadruped_arm/quadruped_arm/tasks/manager_based/zyb_real_grasp/env_cfg.py`
- the associated scene, event, and physical-contract modules

The reference package was not copied over the active project source and no old
checkpoint was loaded. The current adapted implementation is
`scripts/phase2_tandem_grasp_reference_replay.py`; it imports the active TANDEM
scene/configuration and preserves the active physical contract.

Reused information is limited to deterministic arm/gripper keyframes,
finger-pad frame convention, closed-loop alignment, retention logic, and event
measurements. The adapted run is labelled a privileged fixed-basin calibration
and does not count as policy evaluation.

