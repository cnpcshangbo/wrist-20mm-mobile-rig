# Wrist Tracking Under 20 mm on the Mobile Rig — Reproduction Package

Reproduction package for **Route D+** (gyro-locked, locally anchored
visual-inertial wrist tracking) and **Route C-v1** (pure-CPU baseline) from
the paper draft *"Wrist Tracking Under 20 mm on the Mobile Rig: A
Reproducible Diagnosis, Baseline, and Evaluation Protocol for UMI-Style Hand
Tracking"* (target: CoRL 2027; Overleaf draft, December 2026).

Intended public home (to be created on push, under the author's personal
account): https://github.com/cnpcshangbo/wrist-20mm-mobile-rig

## Headline result (reference outputs in `reference/`)

| Method | 4-arm mean | 4-arm median | Best window | Notes |
|---|---:|---:|---:|---|
| Route D+ (`route_d_plus_accel.py`) | **18.6 mm** | 15.1 mm | 12.2 mm | 19.3 / 20.5 / 17.7 / 16.9 mm per arm; 19.0 mm frame-weighted over 1,800 holdout frames; 8/12 windows < 20 mm; 0 teleports |
| Route C-v1 (`route_c_local_gyro_ba.py`) | 24.8 mm | 16.6 mm | 11.6 mm | Pure CPU, no neural network, no GPU |
| Dense-VO baseline (prior best) | 68.3 mm | 54.3 mm | 34.2 mm | Same protocol, same anchors |

Protocol: 12 five-second holdout windows on `mobile_umi_test_3` (4 on `ep1`,
2 on `ep2`); metric is mean absolute position error in mm, world frame, with
**zero post-hoc Sim(3) fitting on holdout**. All calibration and anchors come
strictly from non-holdout frames. See the paper draft and
`reference/route_dplus_vs_baseline.png` for the per-window comparison.

## What is in this package

| File | What it is |
|---|---|
| `route_a_wrist_map_pnp.py` | Shared data module (dataset paths, calibration, video/IMU loading, gyro helpers) **and** Route A. All machine-specific paths are resolved here (see below). |
| `calibrate_tgc_sampson.py` | Short-baseline (10-frame) Sampson hand–eye calibration of `T_gc`. Writes `tgc_sampson.json`. |
| `diag_gyro.py` | Diagnostic: 300 Hz gyro rotation accuracy over the holdout windows. |
| `diag_tgc_ba.py` | Diagnostic: why episode-global `T_gc` bundle adjustment fails. |
| `route_c_local_gyro_ba.py` | Route C-v1: local-window Schur-complement gyro-visual BA (pure CPU). |
| `route_c_v2.py` | Route C-v2 (ablation: gyro-voter filter; regressed on `ep1`). |
| `route_b_vggt.py`, `route_b_vggt_v2.py` | Route B / B-v2: VGGT-1B-only ablations. |
| `route_d_vggt_gyro_ba.py` | Route D: gyro-aligned VGGT-1B + local-window BA (imported by D+). |
| `route_d_plus_accel.py` | **Route D+ (winner): Route D + 300 Hz accelerometer factor.** |
| `tgc_sampson.json` | Checked-in hand–eye calibration used by D+ and C-v1 (also regenerable with step 2 below). |
| `reference/route_d_plus_results.json` | Reference output of Route D+ (18.6 mm). |
| `reference/route_c_local_ba_results.json` | Reference output of Route C-v1 (24.8 mm). |
| `reference/route_dplus_vs_baseline.png` | Per-window chart (Route D+ vs dense-VO baseline). |
| `requirements.txt` | Pinned Python package versions. |
| `run_repro.sh` | Runs steps 2–3 and compares against `reference/`. |

## Data (NOT included — download from Hugging Face)

All data is Starpilot's **public** Hugging Face data. The package contains no
Starpilot data. The samples repository declares `license: other`; check
Starpilot's terms before redistributing anything derived from it.

```bash
# 1. Episode data: poses + wrist videos (LeRobot v3.0)
hf download starpilot-ai/mobile_umi_test_3 --repo-type dataset \
    --local-dir "$WRIST_DATA_ROOT"
#    layout must be: data/chunk-000/file-000.parquet, videos/observation.images.wrist_{A,B}/chunk-000/file-000.mp4

# 2. Per-episode samples: calibration, IMU, trajectories
hf download starpilot-ai/starpilot-mobile-umi-samples --repo-type dataset \
    --include "mumi_mobile_umi_test_3_ep1/*" \
    --include "mumi_mobile_umi_test_3_ep2/*" \
    --local-dir "$WRIST_SAMPLES_DIR"
#    layout must be: mumi_mobile_umi_test_3_ep{1,2}/{calibration,imu,trajectories}/

# 3. VGGT-1B code and weights (upstream: facebookresearch/vggt, facebook/VGGT-1B)
git clone https://github.com/facebookresearch/vggt.git "$WRIST_VGGT_ROOT/source"
hf download facebook/VGGT-1B model.safetensors \
    --revision 860abec7937da0a4c03c41d3c269c366e82abdf9 \
    --local-dir "$WRIST_VGGT_ROOT/weights"
#    weights file: model.safetensors, 5,026,367,224 bytes,
#    sha256 f164acf60724910d… (full hash in the lab run log; verify after download)
```

## Paths (environment variables)

Every machine-specific path is resolved once, in
`route_a_wrist_map_pnp.py`, from these variables. Defaults point at the lab
server where the result was produced; set them to reproduce elsewhere.

| Variable | Default (lab server) | Contents |
|---|---|---|
| `WRIST_OUT_DIR` | the directory containing the scripts | `tgc_sampson.json` is read from here; result JSONs are written here |
| `WRIST_DATA_ROOT` | `/mnt/mtrail-nas/starpilot-data/validation-full-corpus/data/mobile_umi_test_3` | `data/chunk-000/file-000.parquet`, `videos/` |
| `WRIST_SAMPLES_DIR` | `/home/leichengadmin/starpilot-qc/public-extra/starpilot-mobile-umi-samples` | `mumi_mobile_umi_test_3_ep1/`, `mumi_mobile_umi_test_3_ep2/` |
| `WRIST_VGGT_ROOT` | `/home/leichengadmin/vggt-litter-trial-20260930` | `source/` (vggt checkout), `weights/model.safetensors` |

No other file in this package contains a machine-specific path.

## Environment

- Python 3.12; see `requirements.txt` for pinned versions. The reference run
  used Python 3.12.16, torch 2.15.0+cu132 (CUDA 13.2), numpy 2.2.6,
  scipy 1.18.1, opencv-python 5.1.0.95, pyarrow 26.0.1, safetensors 0.8.0,
  einops 0.8.2.
- Route D+ needs a CUDA GPU with at least ~8 GiB free VRAM (VGGT-1B
  inference uses ~4.2 GiB; zero training runs). Route C-v1 needs no GPU.
- Install: `pip install -r requirements.txt` (the file points pip at the
  CUDA 13.2 PyTorch index; for a different CUDA version, install torch
  separately first).

## Reproduce the headline numbers

```bash
export WRIST_DATA_ROOT=/path/to/mobile_umi_test_3
export WRIST_SAMPLES_DIR=/path/to/starpilot-mobile-umi-samples
export WRIST_VGGT_ROOT=/path/to/vggt
export WRIST_OUT_DIR=.          # results land next to the scripts
PY=python3                      # or the path to your env's python

# 1. Gyro diagnostic (optional, ~1 min, CPU)
$PY diag_gyro.py

# 2. Hand-eye calibration (CPU; regenerates tgc_sampson.json)
$PY calibrate_tgc_sampson.py

# 3. Route D+ (~7 min, ~4.2 GiB VRAM) -> route_d_plus_results.json
$PY -u route_d_plus_accel.py

# Optional: pure-CPU Route C-v1 (~6 min) -> route_c_local_ba_results.json
$PY -u route_c_local_gyro_ba.py
```

Or run it all (steps 2–3 plus the comparison) with:

```bash
bash run_repro.sh
```

Expected output tail of step 3:

```
================ ROUTE-D+ OVERALL ================
  4-arm mean-of-means: 18.6 mm  ([19.3, 20.5, 17.7, 16.9])
```

`run_repro.sh` compares the fresh 4-arm mean against
`reference/route_d_plus_results.json` (18.6 mm) and reports PASS if it matches
within 0.5 mm, printing the exact numbers either way. VGGT inference,
KLT/SIFT tracking and the bundle adjustment are deterministic given the same
inputs, so a correct reproduction should match to ~0.1 mm; a larger gap means
something differs (data version, weights revision, or environment) — do not
adjust numbers to match.

## Scope: what this does NOT prove

- **Gap-bridging, not end-to-end.** Route D+ anchors to dataset `Hw` poses
  outside each holdout window. Fully self-anchored world-frame tracking still
  carries a ~31 mm (`ep1`) / ~17 mm (`ep2`) head-SLAM translation floor.
- **Fixed-cell datasets are a no-go on current data.** The 20 fixed-cell
  YAMGripper / `umiSample` datasets need three inputs from Starpilot (wrist
  intrinsics; ≥200–300 Hz raw IMU; 16-bit metric depth or calibrated
  base-camera extrinsics) before Route D+ can run there. This package covers
  the mobile rig only.
- **Worst window.** `ep1 B [300,450)` (a one-second occlusion) scores
  33.9 mm mean / 120.7 mm max. The 18.6 mm headline is a mean over 12
  windows, not a per-window guarantee.

## Provenance

Produced 2026-12-11 by an Antigravity agent (Gemini 4 Neon) inside Orca on
an RTX 5090 server, in about an hour from brief to written report, with zero
GPU training runs. The full write-up is `WRIST_20MM_ORCA_REPORT.md` (shared
with Starpilot 2026-12-11) and the paper draft *"Wrist Tracking Under 20 mm
on the Mobile Rig"* (CoRL 2027 target). Every number in the paper draft was
checked against the result JSONs in `reference/` and the dense-VO score file.
