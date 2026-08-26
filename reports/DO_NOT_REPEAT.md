# Do Not Repeat

- Do not run ad-hoc SHA256/MD5 checks or add file-hash gates. LFS pointer/content normalization is the only asset integrity operation recorded here.
- Do not repeat the full historical Wheel5, multi-teacher, or wheel-only negative experiment set during Phase 0.
- Do not use the broad `/isaac-sim/exts/* /isaac-sim/extscache/*` `PYTHONPATH` workaround. It bypasses Kit extension registration and caused the `omni.kit.context_menu` `None` path failure.
- Do not repeatedly retry the hanging unscoped `git lfs pull`; use a targeted, phase-specific recovery if a missing asset becomes necessary.
- Do not promote `physical_safe_wheel5_multiteacher_smoke/model_4.pt` or `physical_safe_wheel5_wheelonly_mt_30/model_29.pt`.
- Do not interpret weak yaw as a migration failure or start yaw/PPO/residual-RL tuning in Phase 0.
- Do not blind-tune damping, stiffness, friction, effort, or turn gains. After
  Phase 0, any such change requires one causal hypothesis, a fixed A/B, a
  bounded budget, and a complete metric record; first audit HRL stage wiring,
  action mapping, command observability, teacher targets, residual limits,
  rewards, and PPO gradient paths.
- This is the active project principle: 不要盲调参数。遇到问题先从 HRL
  stage wiring、动作映射、命令可观测性、teacher target、residual projection、
  reward/credit path、PPO 更新路径和部署动作契约找原因；没有新因果证据，
  不重复训练或扫描物理参数。
- Do not call a zero wheel-residual imitation target a yaw teacher. The
  command-to-wheel executor and the learned residual must be measured
  separately.
- Do not run another candidate in the same wheel-gain, differential-scale, or
  track-width family after the BASE/MID/HIGH and nominal-anchor A/B evidence.
  The next change must be structural and must name the changed action/credit
  path before it is run.
- Do not continue `command_base_v2_wheel_residual_resume100`; its side-average
  residual branch worsened +30 replay and was rejected.
- Do not promote or continue
  `command_base_v2_teacher_wheel_student_resume100` without a new causal
  hypothesis. Its nonzero yaw teacher and `yaw_only` projection still worsened
  student-only +/-30 speed/completion behavior.
- Do not use teacher-protected training termination metrics as deployment
  evidence. A teacher-student checkpoint must pass the same student-only
  fixed-seed trace gate before promotion.
- Do not sweep `actual_speed_limit` or `actual_speed_brake_margin` after the
  fixed BASE_V2 -60 degree guard A/B. It delayed completion without closing
  sustained actual-speed over-limit, so this action-boundary candidate is
  rejected.
- Do not promote or keep iterating the old free joint residual, the
  rate-limited leg branch, or the unvalidated coordinator after a no-rollout
  `status=124` run. A timeout before environment completion is a runtime record,
  not a control result.
- Do not run another BASE_V2 curvature/basis or projection-scale sweep. The
  fixed `vx*wz` A/B was rejected and the bounded adaptation already produced a
  usable candidate.
- Do not extend BASE_V2 PPO beyond the bounded 100-iteration adaptation unless
  a new valid acceptance trace disproves the current candidate. Freeze
  `command_base_v2_resume100/model_99.pt` and inspect the action/teacher/gate
  contract before authorizing any new training.
- Do not repeat the pre-repair `status=124` Kit run. Its cause is recorded as
  Nucleus/S3 visual-asset resolution; use the local color-only scene config for
  all headless control and HRL tests.
- Do not change effort, damping, stiffness, friction, track width, or wheel
  gains merely because the BASE_V2 trace contains torque-cap samples. The
  current evidence is a monitoring caveat (`14.1%--21.7%` last-window
  wheel-channel torque cap, `0%--1.3%` wheel-channel speed above `3 rad/s`),
  not a causal parameter result.
- Do not launch unrestricted multi-teacher/residual RL or upper HRL to hide a
  missing lower authority provider. A teacher-student experiment is allowed
  only with an explicit deterministic teacher contract, privileged diagnostics,
  a fixed four-quadrant gate, and a bounded training budget.
- Do not claim grasp, placement success, ATEC equivalence, visual performance, or full HRL generalization from the event-field spotcheck.
- Do not train a new model in Phase 0.
- Do not run the generic TANDEM upper config without
  `apply_validated_lower_actuator_envelope`; that path is a known contract
  divergence and produced `7.827851 rad/s` stand wheel speed.
- Do not promote the temporary rear-sign `(1,1,-1,-1)` A/B. The production
  lower contract is all-positive `(1,1,1,1)` and the rear-sign branch retained
  unsafe actual speed.
- Do not claim the TANDEM adapter closes the final speed gate. The production
  motion regression still reached `3.276021--4.043001 rad/s`; carry this
  caveat into upper HRL results and do not answer it with a physical sweep.
- Do not continue `tandem_locomotion_skill_gate/.../model_7.pt` as a lower
  policy. Its raw student-only stand replay reached `4.082228 rad/s`; the
  bounded 8-iteration training result is rejected until a new leg action
  projection/teacher contract exists.
- Do not remove the `frozen_default` action-ownership gate from the stable
  engineering variant while the learned leg/support path lacks a fixed-seed
  stand pass. The gate is structural and must not be replaced by physical
  parameter tuning.
- Do not expand the upper command PPO action beyond the certified two
  dimensions or let a teacher/wrapper write hidden lower residuals. The
  current upper task uses `base_command=2` and `base_executor=0`; promotion
  requires student-only evidence with those same widths and ownership flags.
- Do not treat the short upper model_7 distance change (`0.817281` to
  `0.812512 m`) as navigation success. It is a structural/safety gate only;
  upper HRL credit and goal-following remain open.
- Do not promote the reward-only upper teacher-target checkpoint. Its short
  student replay improved mean distance only to `0.809123 m`, raw actor output
  reached `1.522045`, and teacher error reached `4.516390`. Do not repeat the
  same branch by sweeping teacher weight, sigma, heading gain, or yaw gain.
- Do not call the direct analytic-teacher rollout a navigation pass. Its
  aggregate progress was dominated by one of four environments; per-env data
  showed three non-improving cases. Use it only as a command-authority and
  PPO-credit separation test until paired-start evidence exists.
- Do not classify a Kit constructor timeout as a teacher/PPO result when the
  log stops before `ManagerBasedRLEnv` creates `RewardManager`. Record the
  exact timeout and marker boundary, terminate only the exact stale process,
  and use a bounded retry.
- Do not promote the asymmetric critic checkpoint from the bounded gate. Its
  actor/critic widths were correctly 58/60 and safety passed, but distance was
  only `0.817281 -> 0.814181 m`, weaker than ordinary upper PPO. Do not extend
  this exact run without a new credit/goal hypothesis.
- Do not report the 2-D upper navigation replay as a grasp success rate. The
  grasp-skill action layout is separate and must pass physical event tests.
- Do not treat single-finger contact, wrist force, object displacement, or
  gripper closure alone as grasp success. Require bilateral contact, secure
  hold, lift/carry coupling, release, and settle metrics.
- Do not sweep gripper/arm actuator or material parameters to compensate for
  an unproven action/IK/contact mapping. The next Phase 2 change must be a
  structural contract hypothesis with a bounded event log.
