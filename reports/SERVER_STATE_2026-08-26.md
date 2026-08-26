# Server State Snapshot — 2026-08-26

This document records the curated Git snapshot prepared from the active server workspace. It is an engineering-state handoff, not a claim that Task A or the HRL system is complete.

## Server and Git provenance

- Server workspace: `/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress`
- Snapshot base commit: `497e85f4028b` (`origin/main` at inspection time)
- Working branch before snapshot: `codex/new-server-recovery-20260818`
- Active training/evaluation/play processes at inspection: none
- Robot asset authority remains the official ATEC2026 `b2w_piper.usda`; this snapshot does not introduce an asset or physics change.

## Current Task A HRL state

- Lower unified policy ABI: 243-dimensional actor/critic observation to 16 leg-wheel actions at 50 Hz.
- Upper policy ABI: 97-dimensional observation to 17 outputs.
- Production-mature lower Skills: 0.
- Lower Skill Library frozen: no.
- Upper PPO training unblocked: no.
- Accepted upper checkpoint: none. Previously rejected aligned-reward upper checkpoints remain ineligible.
- Task A is not complete and the approximately 286 m route has not passed its required end-to-end gate.

The authoritative Skill Library record in this snapshot is `reports/phase1/atec_skill_training/task_a_skill_library_status_2026-08-24.json`, schema `tandem.task_a.skill_library_status.v24`.

## Latest completed experiment

The independent learned Recovery Outcome branch completed its predeclared 3-pair, 768-environment screen. Models 2/4/6/7 recovered 84/80/82/78 environments versus the 76/768 source baseline, with zero terminations, but every model violated the fixed wheel-p99 limit of 12 rad/s; model 2 also regressed one seed pair. Therefore:

- no checkpoint was eligible;
- Recovery-to-Traverse transition evaluation was correctly skipped;
- no Recovery Skill was accepted;
- lower-library freezing and upper PPO remain blocked;
- the branch must not be repeated, extended, retuned, or promoted by relaxing the gate.

Decision evidence: `reports/phase1/atec_skill_training/slope_regular_recovery_outcome_train8_decision_20260825.json`.

## Snapshot inclusion policy

The Git snapshot includes current source, configuration, training/evaluation scripts, and curated text/JSON evidence. It intentionally excludes generated or heavyweight runtime artifacts:

- Python bytecode and caches;
- checkpoints, teacher datasets, and external pretrained weights;
- raw CSV traces and evaluation matrices;
- PID, exit, done, status, and transient job files;
- logs, videos, archives, and other generated outputs.

These exclusions prevent credentials, runtime noise, and large binary artifacts from being mistaken for reproducible source state. Checkpoints remain on the server and must be transferred separately through the documented artifact/handover process when explicitly required.
