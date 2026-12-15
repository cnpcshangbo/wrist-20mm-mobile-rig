# Arm J — Unused-information audit across on-disk datasets (2026-12-15)

Motivation: the fixed-cell JET depth videos existed on disk for weeks
before anyone noticed. Arm J audited all 9 Starpilot dataset families
at file-content level (parquet schemas, metadata, calibration/sync
logs, container streams, frame-level checks) for signals the wrist
pipeline had never used. Top finds:

1. **Per-frame auto-exposure timestamps** (`logs/recording/mono_*_frames.csv`):
   true wrist exposure midpoint +7.47 ms vs assumed constant
   `tc = +4.0 ms`, swinging 5.11–6.21 ms inside single holdout
   windows on ep1_B/ep2_B. Zero-parameter replacement for constant
   `tc`.
2. **Public 1920×1200 unblurred wrist videos** already in
   `starpilot-ai/starpilot-mobile-umi-samples` (416 MB); the pipeline
   had run on 640×400 AV1 with 51.8–65.5% face-blur and 54.3–60.9%
   screen-blur corruption. 1920p: 0% screen blur, 1.77–1.83×
   sharpness even downsampled.
3. **Cross-gripper ArUco cube visibility** (`cube_models.json`,
   `markers.json`): wrist A sees gripper B's cube on 72/593 frames of
   ep2_A (26 inside a holdout window); finger tags auto-locate the
   protruding-finger mask. Exact 6-DoF fiducial anchors.
4. **Fixed-cell provenance:** `pose_abs` comes from HTC Vive Tracker
   3.0 Lighthouse pucks visible on the grippers; 2–4 rigidly static
   base cameras per cell; the 56.5% dead-IMU statistic applies only
   to July Cells 02–05 — cell1 + May YAMGripper + Cell-01
   (~104k frames) have 100% live 30 Hz IMUs.
5. In-take ChArUco calibration episode, raw int16 IMU saturation
   flags, `world_up.json`, sync/QC fields; zero audio streams
   anywhere.

Verdict: fixed-cell 20 mm no-go **unchanged** (still no wrist
intrinsics, no raw metric depth, no ≥200 Hz IMU), but the asks to
Starpilot sharpen (Vive tracker extrinsics/provenance, raw z16 +
intrinsics, raw ≥200 Hz IMU). Finds 1–3 fed Arm K.

Provenance: arm J report `WRIST_20MM_ARM_J_REPORT.md` (lab copy,
2026-12-15). Audit only; no solver code.
