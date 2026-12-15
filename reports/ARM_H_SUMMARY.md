# Arm H — Online VCE on TRUMI, second UMI rig (2026-12-15): positive

Component ablation on the public TRUMI pilot dataset
(`DecisionFacts/Physical-AI-UMI-bottle-opening-with-right-gripper`,
CC BY 4.0; GoPro 13 Max Lens, 200 Hz GPMF IMU) against the ORB-SLAM3
reference trajectory (not mocap). 10 held-out 5 s windows,
pre-registered, NaN-poison verified:

- Online VCE: **14.43 mm** vs tuned fixed weights **15.52 / 16.06 mm**
  vs per-window oracle **12.60 mm**; 7/10 < 20 mm; 0 teleports.
- Blowup window `demo_L [1200,1350)`: 45.81 → **26.85 mm** (oracle
  24.70) — same failure mode and recovery as on the Starpilot rig.
- Limits: n=10, bootstrap CIs cross zero, SLAM reference, ~90% of gain
  is weight-level adaptation / ~10% timing, one low-parallax window
  regresses.

Provenance: arm H report `WRIST_20MM_ARM_H_REPORT.md` (lab copy,
2026-12-15). Solver code not packaged in this repo; numbers are the
original pre-registered run.
