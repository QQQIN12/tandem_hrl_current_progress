# TANDEM-HRL execution principles

Updated 2026-08-19 after the P1.1 yaw-authority review.

项目硬原则：不要盲调参数。遇到问题先从 HRL 框架、动作契约、命令可观测性、
teacher-student 目标、reward/credit path 和 PPO 更新路径找原因；没有新的
因果证据，不重复训练、不扫描物理参数。

1. Do not blind-tune physical parameters. A physical or controller parameter
   may change only when there is one explicit causal hypothesis, a fixed
   comparison condition, a bounded test budget, and a recorded outcome.
2. When the base is safe but command authority is weak, inspect the action
   contract before changing USD, actuator, damping, friction, or stiffness:
   command mapping, wheel order/sign, action scale, command observability,
   reward targets, teacher outputs, residual limits, and PPO gradient paths
   are the first audit surface.
3. Separate deterministic teacher authority from learned residual authority.
   A teacher must be able to produce the requested motion before PPO is asked
   to imitate or refine it; a zero wheel-residual target must not be described
   as a yaw teacher.
4. Freeze the upper HRL layers while the lower chassis contract is being
   identified. Re-enable upper task/skill outputs only after the lower
   four-wheel path passes the same standing, command-following, overspeed,
   contact, and long-horizon checks.
5. Wheel lock is a diagnostic ablation only. It does not remove wheel contacts,
   wheel inertia, or wheel-related dynamics, and it cannot be promoted as the
   final four-wheel-leg platform.
6. Every test record must include the exact task/config, checkpoint or zero
   action mode, command set, env count, step count, wall time, exit status,
   non-finite count, tilt/height/contact failures, body velocity/yaw response,
   actual wheel speed, torque saturation, and the decision made from it.
7. Do not use blind parameter tuning as the default response to a chassis
   failure. First test HRL action structure, command observability, teacher /
   student targets, residual projection, action-rate constraints, reward
   credit assignment, and PPO gradient paths with bounded A/B experiments.
   PPO or teacher-student training is allowed only when its deterministic
   teacher contract and safety gate are explicit; it must not mask missing
   deterministic control authority.

Current policy-path hypothesis: the P1.1 tests had correct command signs and
stable contacts but only 0.005--0.033 yaw authority, while TACTIC's main env
used direct wheel velocity actions and its teacher-match reward treated wheel
channels as zero residuals. The next comparison therefore changes the action
contract to an explicit bounded command teacher and keeps the physical asset
envelope fixed; it is not a damping or actuator sweep.

8. An upper HRL config must reuse the validated lower actuator and action
   contract. If the same command behaves differently because the upper config
   silently changed effort, velocity, damping, signs, or action ownership,
   classify that first as an integration/wiring defect. Do not respond by
   tuning those physical values. The fix must be a contract-consistency patch
   followed by a fixed A/B and a production replay.
9. A learned leg/support output that fails the fixed student-only stand gate
   must not be allowed to own the chassis merely because PPO training exited
   successfully. Use an explicit action-ownership gate or a privileged zero
   posture teacher as an engineering fallback, record the raw-versus-gated
   A/B, and keep the rejected checkpoint frozen until its action contract is
   redesigned.
10. Upper HRL policy actions must be the smallest deployable command contract.
    For the current chassis this is two normalized `(vx,wz)` dimensions; the
    frozen lower executor contributes zero policy dimensions. A teacher or
    wrapper is not allowed to hide extra lower authority during training.
    Every upper checkpoint must pass an independent student-only replay with
    the same action width and ownership flags before promotion.
11. A reward-only target is not automatically a teacher-student solution.
    First run the target directly through the deployable action contract, then
    compare paired-start student-only traces. If the target is computed from
    state already visible to the student, classify it as reward shaping rather
    than privileged distillation. Do not sweep teacher weight, sigma, or gains
    after a weak A/B; change the credit structure only with a new causal
    hypothesis.
12. An asymmetric critic is a no-leak teacher design only when the actor and
    critic observation dimensions are recorded separately. A critic-only
    target may improve value estimation, but it is not a navigation result;
    promotion still requires the actor's student-only replay. If the bounded
    A/B does not improve per-environment progress, freeze the architecture and
    move to a new credit/goal hypothesis.

13. A navigation actor with `vx/wz` output is not a grasp actor. Do not report
    grasp success until physical bilateral contact, secure hold, lift, carry,
    release, and settle are all measured from natural object dynamics.
14. A Kit constructor timeout before `env_constructed` is a runtime-invalid
    sample, not a PPO/physics result. Record the marker boundary and exact PID
    cleanup, then apply at most one bounded retry for that hypothesis.
