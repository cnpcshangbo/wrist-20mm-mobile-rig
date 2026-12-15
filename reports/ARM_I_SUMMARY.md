# Arm I — Inverting fixed-cell JET depth videos (2026-12-15)

Question: can the fixed-cell 8-bit JET pseudocolor depth videos be
inverted to approximate depth that helps wrist estimation, while
waiting for raw 16-bit metric depth?

- Colormap is OpenCV-compatible JET (blue near, red far); display
  scale looks stable on the tested wrist (camera-attached gripper
  patch code invariant across frames), favouring a fixed mapping over
  per-frame normalization. Black = missing, must stay missing;
  core-mask coverage ~50% of pixels; H.264 chroma mixing corrupts
  depth boundaries (rejected fraction 63% at boundaries vs 2.3%
  elsewhere).
- Relative geometry is real: per-point recovered depth cuts median
  held-out image-motion error **0.884 → 0.479 px**; shuffling depths
  raises it to 1.09–1.11 px.
- Position evidence is weak: 60.20 → 45.43 mm agreement with recorded
  gripper positions across 32 gaps, but shuffled depth reaches
  49.91 mm, and with the camera-to-gripper transform held fixed
  correct vs shuffled depth is 55.04 vs 55.09 mm. No independent
  position reference exists; these measure agreement under endpoint
  anchoring, not absolute accuracy.

Verdict: **keep the inverse for relative geometry, surface selection
and debugging; fixed-cell 20 mm decision stays no-go.** Defer metric
tuning until a synchronized raw export + calibration arrive;
assigning nominal millimetres to colours would hide the largest
uncertainty (unknown range law).

Provenance: arm I report `WRIST_20MM_ARM_I_REPORT.md` (lab copy,
2026-12-15). Decoder code not packaged in this repo.
