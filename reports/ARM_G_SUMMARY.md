# Arm G — Online VCE on EuRoC (2026-12-15): negative, bounds the claim

Stereo VI-BA on EuRoC MH_01–05; tuning on MH_01 only, config
pre-registered (SHA-256) before scoring MH_02–05. SE(3)-aligned ATE
RMSE, held-out mean:

- Online VCE: **0.097302 m**; fixed tuned weight: **0.089945 m**;
  per-flight oracle: **0.077987 m**. VCE loses on all four flights
  (+8.18%); robust to Sim(3) alignment and leave-one-out.
- Diagnostic γ=1.5 variant: 0.082157 m, but the gain is a lower weight
  level, not per-window timing (constant-level control: 0.082105 m).
- Interpretation: without gyro-bridge tilt corruption (clean drone
  VIO), adaptive weighting adds variance. VCE's value is specific to
  UMI-class handheld rigs.

Provenance: arm G report `WRIST_20MM_ARM_G_REPORT.md` (lab copy,
2026-12-15). Solver code not packaged in this repo; numbers are the
original pre-registered run. EuRoC: Burri et al., IJRR 2016,
doi:10.1177/0278364915620033.
