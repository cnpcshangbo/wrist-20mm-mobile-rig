# Arm E — Head–wrist shared landmarks (2026-12-15): clean negative

Pre-registered shared-landmark coupling on top of Route D, same
12×5 s holdout protocol on `mobile_umi_test_3`, design decisions on
non-holdout validation only, NaN-poison leakage check bit-identical.

- Route E-CPU: **11.562 mm** vs Route D-CPU **11.515 mm** (+0.047 mm,
  block-bootstrap 95% CI [−0.020, +0.114]); 11/12 < 20 mm; failure
  window `ep1_B [1500,1650)` 8.42 mm; 0 teleports.
- Mechanisms: head/wrist FOV non-overlap (57–64° median optical-axis
  angle, 0 active links on 5/12 windows); dataset `Hw` drift poisoning
  confirmed (+0.228 mm global anchoring, +0.863 mm oracle) and
  neutralized by local endpoint-midpoint anchoring / free 6-DoF gauge;
  oracle-matcher ceiling 11.109 mm.
- Verdict: not adopted; complexity not justified on this rig geometry.

Provenance: arm E report `WRIST_20MM_ARM_E_REPORT.md` (lab copy,
2026-12-15). Solver code not packaged in this repo; numbers are the
original pre-registered run.
