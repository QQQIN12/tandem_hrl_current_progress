# Phase B Decision

## Decision: PASS_WITH_ENVELOPE

### Passed

- Data-disk workspace established under `/root/gpufree-data/tandem_hrl_workspace`.
- Main repository cloned with LFS smudge disabled; recovery branch `codex/new-server-recovery-20260818` created.
- Core USD and checkpoints are full files at the documented paths; no Release bundle was needed for Phase B/0/1.
- `quadruped_arm` editable install succeeded without upgrades.
- Isaac Lab/Sim full headless experience loaded the L40 GPU, project extensions, USD, and the project task code.
- Phase 0 base and HRL spotchecks provide downstream runtime evidence.

### Envelope

- The unscoped standard `git lfs pull` stalled on the server network. Only phase-required core assets were recovered; non-core pointers remain deferred.
- The minimal Isaac Lab headless experience omitted `omni.replicator.core` for this environment path. The validated runtime entry is the full experience with `--headless`.
- First full-experience startup resolved one missing Isaac Sim URDF extension from the configured registry. This is recorded as runtime-environment evidence; no source or pip dependency upgrade was performed.
- Real-grasp/ATEC/visual Release content remains outside the current phase envelope.

### Gate

Phase B is sufficient to continue into Phase 0 and then Phase 1 within the frozen paths and runtime envelope above.
