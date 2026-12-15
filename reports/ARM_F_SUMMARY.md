# Arm F — Cross-episode generalization (2026-12-15): calibration bottleneck

Frozen Route D-CPU (zero re-tuning) on the unseen public episode
`mobile_umi_test` ep0 (2026-10-06, 6×5 s windows, NaN-poison verified):

- ep0: **25.618 mm** (A 32.80 / B 18.44; 3/6 < 20 mm; 0 teleports) —
  does not hold the 20 mm line.
- Pooled ep0+ep1+ep2 (18 windows): **16.22 mm, 14/18 < 20 mm**.
- ep1↔ep2 cross-episode CV (zero target calibration): **13.610 mm**,
  11/12 < 20 mm, failure window 7.02 mm.
- Ranking holds: all frozen routes 25.6–26.9 mm on ep0, D-CPU first.
  Hardware params generalize: IMU offset +4.14/+4.25 ms (vs
  +4.26–4.32 ms), lever arm resolves 180° cube flip.
- Root causes: hand-eye drift 40–65 mm on short/low-excitation takes;
  low-tilt gravity/bias degeneracy (1.17 m/s² leak); fixed crop mask;
  ~22 mm monocular scene floor. Exploratory fixes → ≈22 mm on ep0.

Provenance: arm F report `WRIST_20MM_ARM_F_REPORT.md` (lab copy,
2026-12-15). Solver code not packaged in this repo; numbers are the
original frozen-config run.
