# Arm K — Integrating unused information into Route D (2026-12-15): 9.658 mm

Route D plus Arm J's unused-information finds, selected as a
validation-only ablation ladder (`NAT-24` + tilt stress suite),
pre-registered (`PREREGISTRATION_K.md`, SHA-256 locked) before the
single real-holdout run. Identical protocol: `mobile_umi_test_3`,
12×5 s holdout windows, 4-arm mean absolute world-frame position
error, no post-hoc Sim(3), dual-hand NaN-poison leakage bit-identical
(`max|Δp| = max|ΔR| = 0`).

- **Route K-CPU: 9.658 mm** pure CPU (10.52 / 7.92 / 10.36 / 9.83 per
  arm; pooled 9.512; RMS 11.60; median 7.70; **12/12 < 20 mm**, worst
  15.75 mm; failure window `ep1_B [1500,1650)` **5.56 mm**; 0
  teleports). −1.857 mm vs D-CPU 11.515 (block-bootstrap 95% CI
  [−3.010, −0.719]; 12-window CI [−3.106, −0.753]; 11/12 improved);
  −1.730 mm vs D+ VGGT hybrid 11.389.
- **Attribution:** #1 finger-tag automatic crop mask (≈−1.4 mm;
  hardcoded `MASK_X` cut 73 px of workspace on A, leaked own-finger
  tags x ∈ [423, 470] on B). #2 cross-gripper ArUco cube `t_gc`
  refinement (≈−0.9 mm; exposed 12–16 mm Sampson hand-eye bias, both
  wrists to 1–2 mm physical symmetry) + inside-gap cube anchors
  (tilt-stress worst case 33.55 → 21.89 mm). Per-frame exposure
  timing and 1920p-clean tracking: positive standalone, marginally
  negative inside the full pipeline (+0.13 / +0.10 mm LOO), kept per
  validation selection. Native-1920p tracking rejected on validation
  (+2.35 mm).
- **Frozen unseen ep0 — negative, root-caused:** frozen K-CPU
  **48.340 mm** vs frozen D-CPU 25.618 mm. Causes are calibration,
  not tracking: widened auto-mask tripped a discontinuous
  pair-selection threshold in single-episode hand-eye (discarding most
  pairs, collapsing `t_gc`); with all pairs restored, ep0_A's mask
  admits the moving grasped cardboard box into the epipolar fit.
  Rig-level `T_gc` transfer diagnostic (post-hoc, labelled): ep0
  **20.865 mm** — rig calibration, never single-episode Sampson, is
  the decisive prerequisite. No pooled Route K claim across episodes.

Provenance: arm K report `WRIST_20MM_ARM_K_REPORT.md` (lab copy,
2026-12-15); scores in `reference/route_k_scores.json`. Solver code
not packaged in this repo yet; numbers are the original
pre-registered run, not a clean-directory re-run.
