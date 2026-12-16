# Sub-Centimeter Wrist Tracking on UMI-Class Handheld Rigs: Accuracy, Generalization, Calibration

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](requirements.txt)
[![Pre-registered](https://img.shields.io/badge/evaluation-pre--registered-green.svg)](PREREGISTRATION_K.md)

**9.7 mm mean wrist-pose error on held-out windows (12/12 under 20 mm)** —
gap-bridging visual-inertial tracking for UMI-style handheld grippers,
built for offline pose-label quality: accuracy, cross-episode
generalization, and calibration robustness first. The IMU weight is
estimated **online per window** (Foerstner variance component estimation)
so corrupted windows automatically down-weight the accelerometer, clock
offsets and the IMU lever arm are jointly self-calibrated, and Route K
(pre-registered, 2026-12-15) adds a finger-tag automatic crop mask and
cross-gripper ArUco cube calibration on top of Route D. Pre-registered
evaluation, selection-bias audited; Routes D/H/G/F are clean-checkout
reproducible from this repo, Route K code packaging is pending (see
[Route K](#route-k-unused-information-integration-2026-12-15)).
On an unseen third public episode the frozen pipeline does **not** hold
20 mm — per-episode calibration quality is the bottleneck, and a rig-level
calibration transferred from other episodes recovers it to 20.9 mm (see
[Generalization and limits](#generalization-and-limits-arms-eh-2026-12-15)).
(Incidental fact: the current pipeline happens to run on CPU with no
neural network; compute cost is not the objective here.)

[Research note](https://cnpcshangbo.github.io/posts/2026/12/wrist-20mm-mobile-rig/) |
[Paper draft](#citation) (CoRL 2027 target) |
[Arm reports E-K](reports/) |
[Demo](#one-click-demo-synthetic-mechanism-isolation) |
[Reproduce](#reproduce-the-headline-numbers)

![Method diagram](assets/method_diagram.png)

![Per-window holdout errors](assets/route_d_per_window.png)

## Results at a glance

| Setting | Result | Reference |
|---|---|---|
| **Route K** (Route D + finger-tag mask + cross-gripper cube calibration) | **9.658 mm**, **12/12 windows < 20 mm**, worst 15.75 mm | `mobile_umi_test_3`, 12x5 s holdout, pre-registered |
| Route D (online VCE + joint self-calibration) | 11.515 mm, 11/12 windows < 20 mm | same protocol, pre-registered |
| Route D+ (cached VGGT hybrid) | 11.389 mm, 12/12 < 20 mm | same protocol |
| Failure window `ep1 B [1500,1650)` | 36.51 -> **5.56 mm** (Route K; 8.38 mm Route D) | gyro-bridge tilt corruption, recovered by VCE |
| Unseen episode ep0, frozen (6 windows) | Route D 25.618 mm; Route K 48.340 mm (root-caused, see below); rig-`T_gc` transfer diagnostic **20.865 mm** | calibration quality, not tracking, is the bottleneck |
| Pooled, 3 public episodes (18 windows, Route D) | **16.22 mm**, 14/18 < 20 mm | incl. unseen ep0 frozen at 25.618 mm |
| Second UMI rig (TRUMI, VCE ablation) | **14.43** vs 15.52/16.06 mm fixed | blowup window 45.81 -> 26.85 mm |
| EuRoC MH_02-05 (clean VIO) | VCE **loses**: 0.0973 vs 0.0899 m | method is UMI-rig-specific, by design |
| Off-the-shelf SLAM/VO, same protocol | 60-77 mm | COLMAP / Basalt / ORB-SLAM3 / dense VO |

## One-click demo (synthetic mechanism isolation)

```bash
pip install numpy matplotlib
python3 demo.py            # writes demo_output.png
```

![Demo output](assets/demo_output.png)

`demo.py` isolates the core mechanism in a small synthetic gap-bridging
problem (no dataset needed): with a fixed tuned accelerometer weight, a
tilt-corrupted window sags to 233 mm; online VCE detects the corruption from
residuals and recovers it to ~22 mm, while matching the fixed weight on the
clean window. It proves the weight-adaptation mechanism only — the 9.658 mm
headline needs the real data and full pipeline below.

## Data access

The tracking data belongs to **Starpilot** and is **not redistributed** in
this repo (code and reference scores only). Public samples are on Hugging
Face (`starpilot-ai/mobile_umi_test_3`, `starpilot-ai/starpilot-mobile-umi-samples`;
declared `license: other` — check Starpilot's terms before redistributing
anything derived from them). Download and layout instructions are in
[Data](#data-not-included--download-from-hugging-face) below. No trajectory
visualizations derived from Starpilot data are published here.

---

## Headline result (reference outputs in `reference/`)

| Method | 4-arm mean | 4-arm median | Best window | Notes |
|---|---:|---:|---:|---|
| **Route K-CPU (Arm K, pure CPU)** | **9.658 mm** | 7.70 mm | — | **Best route**; Route D + finger-tag automatic mask + cross-gripper ArUco cube `t_gc` refinement/anchors + per-frame exposure timing + 1920p-clean tracking; 10.52 / 7.92 / 10.36 / 9.83 mm per arm; pooled 9.512 mm; **12/12 windows < 20 mm** (worst 15.75 mm); failure window `ep1 B [1500,1650)` **5.56 mm**; 0 teleports. Pre-registered (`PREREGISTRATION_K.md`); solver code packaging pending, scores in `reference/route_k_scores.json`. See "Route K" below |
| **Route D-CPU (Arm D, `run_real_holdout_d_verified.py`, pure CPU)** | **11.515 mm** | 9.01 mm | 7.35 mm | 12.94 / 9.38 / 11.46 / 12.29 mm per arm; pooled 11.396 mm; 11/12 windows < 20 mm (12th: 20.04 mm); failure window `ep1 B [1500,1650)` 8.38 mm; 0 teleports. Pre-registered (`PREREGISTRATION_D.md`). See "Routes H and D" below |
| **Route D+ (Arm D hybrid, same runner)** | **11.389 mm** | 8.61 mm | 6.97 mm | Cached VGGT-1B (no live GPU inference); 12.87 / 9.61 / 11.09 / 11.99 mm per arm; pooled 11.339 mm; **12/12 windows < 20 mm** (worst 17.52 mm); 0 teleports |
| Route H-CPU (Arm A, `run_real_holdout.py`, pure CPU) | 11.87 mm | 8.80 mm | 7.74 mm | Online Förstner VCE only; 13.41 / 9.47 / 11.12 / 13.50 mm per arm; pooled 11.73 mm; 11/12 windows < 20 mm; failure window 8.52 mm; 0 teleports. Pre-registered (`PREREGISTRATION_A.md`) |
| Route H+ (Arm A hybrid) | 11.72 mm | 8.69 mm | 7.55 mm | Cached VGGT-1B; 12.78 / 9.47 / 11.41 / 13.22 mm per arm; pooled 11.52 mm; 12/12 windows < 20 mm (worst 18.89 mm); 0 teleports |
| Route G-CPU (`val_route_f.py`, pure CPU) | 13.9 mm | 10.2 mm | 7.7 mm | No neural network and no GPU; 13.2 / 18.8 / 12.0 / 11.6 mm per arm; pooled 14.6 mm; 10/12 windows < 20 mm; 0 teleports. Config chosen on validation windows only, pre-registered. See "Route G" below |
| Route G+ (`val_route_f.py`, hybrid) | 14.2 mm | 11.3 mm | 7.9 mm | Cached VGGT-1B; 13.4 / 19.3 / 12.4 / 11.9 mm per arm; pooled 14.9 mm; 10/12 windows < 20 mm; 0 teleports |
| Route F+ (`route_f_tdcam_final.py`, hybrid) * | 16.9 mm | 13.2 mm | — | 16.3 / 18.8 / 16.7 / 15.7 mm per arm; 10/12 windows < 20 mm; 0 teleports. See "Route F refinement" below |
| Route F-CPU (`route_f_tdcam_final.py`, pure CPU) * | 19.4 mm | 13.9 mm | — | Under the 20 mm bar with no neural network and no GPU; 7/12 windows < 20 mm; 0 teleports |

\* Route F configs were selected by scoring ~25 configurations on the same
12 holdout windows (selection bias). On 8 fresh non-holdout validation
windows the frozen Route F configs score 23.3 mm (F+) and 22.5 mm (F-CPU) —
neither clears 20 mm out of sample. Route G exists to fix exactly this; see
"Route G" below. The Route F numbers themselves reproduce exactly and have
no data leakage (NaN-poison test, `audit_leakage.py`).
| Route D+ 2026-12-11 (`route_d_plus_accel.py`) | **18.6 mm** | 15.1 mm | 12.2 mm | 19.3 / 20.5 / 17.7 / 16.9 mm per arm; 19.0 mm frame-weighted over 1,800 holdout frames; 8/12 windows < 20 mm; 0 teleports |
| Route C-v1 (`route_c_local_gyro_ba.py`) | 24.8 mm | 16.6 mm | 11.6 mm | Pure CPU, no neural network, no GPU |
| Dense-VO baseline (prior best) | 68.3 mm | 54.3 mm | 34.2 mm | Same protocol, same anchors |

Protocol: 12 five-second holdout windows on `mobile_umi_test_3` (4 on `ep1`,
2 on `ep2`); metric is mean absolute position error in mm, world frame, with
**zero post-hoc Sim(3) fitting on holdout**. All calibration and anchors come
strictly from non-holdout frames. See the paper draft and
`reference/route_dplus_vs_baseline.png` for the per-window comparison.

Off-the-shelf SLAM/VO baselines on the same protocol score far above the
20 mm bar — COLMAP 60.4 mm, dense VO 68.3 mm, Basalt 70.4 mm, COLMAP Local
74.9 mm, ORB-SLAM3 mono 77.4 mm — i.e. Route K-CPU (9.658 mm) is
6.25× / 7.07× / 7.29× / 7.76× / 8.01× lower than those five, respectively
(Route D-CPU 11.515 mm: 5.25× / 5.93× / 6.11× / 6.50× / 6.72×).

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
| `route_d_plus_accel.py` | Route D+: Route D + 300 Hz accelerometer factor. |
| `route_e_spherical_viba.py`, `route_e_v2.py` | Route E intermediate solvers (imported by the Route F scripts). |
| `route_f_precision_viba.py` | Route F core: IMU lever arm `t_gi`, triangular-kernel preintegration, Huber loss, gyro-predicted KLT, analytic Jacobians (`--test-jacobians`). |
| `route_f_refine.py` | Route F ablation refinement (accel weight / Huber / bias-state tuning). |
| `route_f_tdcam_final.py` | **Route F+ (16.9 mm) and Route F-CPU (19.4 mm) winning runs**: +4 ms wrist-camera clock synchronization on top of Route F. |
| `route_f_self_anchored.py` | Fully self-anchored Route F (zero dataset `Hw`): in-head 15.6/16.9 mm, Local-13s world 19.3 mm. |
| `verify_tdcam_and_leakage.py` | Adversarial controls: NaN-poison zero-leakage test + (-4 / 0 / +4 ms) clock-offset sign-reversal control. |
| `reference/route_f_tdcam_final.json` | Reference output of the Route F winning runs (16.88 / 19.43 mm). |
| `val_common.py` | Route G validation protocol: 8 pseudo-holdout windows carved only from `ep1` non-holdout frames, masking helpers, path configuration. |
| `val_route_f.py` | Route F solver (unmodified) under a configurable window set (`--windows pseudo` for validation, `--windows real` for the official holdout). **Route G-CPU (13.90 mm) and Route G+ (14.24 mm) are this harness at the pre-registered configs.** |
| `vggt_pseudo.py` | Runs VGGT-1B (inference only) on the pseudo validation windows to build their VGGT cache. |
| `analyze_val.py` | Tabulates validation-grid results from `val_route_f.py` pickles (incl. hybrid/CPU fusion check). |
| `score_real.py` | Scores real-holdout pickles with the exact headline metric definitions. |
| `audit_leakage.py` | Fourth-arm leakage audit: NaN-poisoned vs clean runs at -4 / 0 / +4 ms, full-precision trajectories captured for exact comparison. |
| `PREREGISTRATION.md` (+ `.sha256`) | Route G configs as pre-registered before any new config was scored on the real holdout. |
| `reference/route_g_scores.json` | Reference output of the pre-registered Route G runs (13.90 / 14.24 mm, per-window). |
| `online_vce_solver.py` | Arm A core: online Förstner VCE-MSE Schur-complement VI-BA solver (`solve_online_vce`). **Route H-CPU (11.87 mm) / H+ (11.72 mm).** |
| `run_real_holdout.py` | Single pre-registered Route H real-holdout run + NaN-poison leakage check + bootstrap CIs vs F/G. |
| `PREREGISTRATION_A.md` (+ `.sha256`) | Route H config as pre-registered before the real holdout was run. The `.sha256` records the original lab copies; repo copies of the solver/runner are path-generalized (see below), the preregistration text itself is byte-identical. |
| `reference/route_h_scores.json` | Reference output of the pre-registered Route H runs (11.874 / 11.719 mm, per-window, bootstrap CIs). |
| `inputs_c.py`, `inertial.py`, `graph.py`, `bridge.py`, `refinement.py` | Arm C joint self-calibration code (credited in Provenance): masked non-holdout inputs, continuous-clock IMU integration, sparse calibration BA (`graph.py::Graph`), gap bridging / span clipping, solver-schedule variants. Route D depends on these. |
| `combo_solver.py` | Arm D combined estimator: Arm A online VCE + Arm C calibration BA (fixed `tc=+4 ms`, free `ti`/`t_gi`) + boundary accel factors (`edge045`). |
| `run_real_holdout_d.py` | Pre-registered Route D real-holdout evaluation library (scoring, bootstrap CIs vs H / Arm C / G / F); locked by `PREREGISTRATION_D.sha256` in its original lab form. |
| `run_real_holdout_d_verified.py` | The exact final Route D runner: pre-registered D-CPU + D+ run, then the zero-leakage check toggling only the 1,800 holdout frames between NaN and clean GT. **Route D-CPU 11.515 mm / D+ 11.389 mm.** |
| `PREREGISTRATION_D.md` (+ `.sha256`) | Route D config as pre-registered before the real holdout was run (same hash note as Arm A). |
| `reference/route_d_cpu_scores.json` | Reference output of the pre-registered Route D runs (11.515 / 11.389 mm, per-window, both bootstrap CIs, calibration log). |
| `PREREGISTRATION_K.md` (+ `.sha256`) | Route K config as pre-registered before the real holdout was run. |
| `reference/route_k_scores.json` | Reference output of the pre-registered Route K run (9.658 mm, per-window, bootstrap CIs, leakage check). Route K solver code is **not** packaged yet (see "Route K"). |
| `reports/ARM_E_SUMMARY.md` … `reports/ARM_K_SUMMARY.md` | Generalization / audit arm summaries (E–K) with provenance; solver code for these arms is not packaged. |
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

The Route E/F scripts additionally read `WRIST_WORK_DIR` (data/work root;
default: the script directory), `WRIST_ORCA_DIR` (where `tgc_sampson.json`
lives; default: script directory), `WRIST_VGGT_CACHE` (cached VGGT-1B
outputs for the hybrid runs; default: `$WRIST_WORK_DIR/self-anchored/vggt_cache`),
and, for `route_f_self_anchored.py`, `WRIST_SELF_ROOT` / `WRIST_SELF_CUBE_DIR`
(self-produced head-SLAM and cube-pose inputs). The Route G scripts
(`val_common.py` and friends) use the same variables, plus
`WRIST_VGGT_PSEUDO_CACHE` for the pseudo-window VGGT cache (default:
`$WRIST_OUT_DIR/vggt_cache_pseudo`). The Arm A/C/D scripts
(`online_vce_solver.py`, `combo_solver.py`, `run_real_holdout*.py`) use the
same variables, with repo-relative defaults (script directory), plus three
optional bootstrap-only locations: `WRIST_REF_PICKLE_DIR` (prior-route
result pickles), `WRIST_ARM_A_DIR` (`real_prereg_H.pkl`) and
`WRIST_ARM_C_DIR` (`real/score.json`). Those pickles are not in this
package; without them the runners still produce the headline scores and
simply skip the bootstrap-vs-prior-routes block. `WRIST_VGGT_CACHE` points
at the cached VGGT-1B outputs the hybrid modes read (default:
`$WRIST_WORK_DIR/self-anchored/vggt_cache`). No file in this package
contains a hard-coded machine-specific path outside the documented
lab-server defaults in `route_a_wrist_map_pnp.py` above.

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

## Route F refinement (2026-12-12)

An independent third run (Antigravity with the Google DeepMind Science
Skills bundle) first reproduced Route D+ (18.60 mm) and Route C-v1
(24.80 mm) to **0.00 mm**, then found three physical modelling errors in
Route D+ and fixed them:

1. **IMU lever arm.** Route D+ assumed the wrist accelerometer sits at the
   gripper-cube origin; it actually sits on the wrist camera board,
   |t_gi| ≈ 62–66 mm from the cube, so the lever-arm term in the
   accelerometer residual was roughly twice too large.
2. **Accelerometer preintegration under saturation.** Boxcar averaging with
   an L2 loss was replaced by exact triangular-kernel (Forster) body-frame
   preintegration with a Huber loss; the wrist accelerometer hits its ±4g
   rail (max |a| = 39.2 m/s²).
3. **+4 ms wrist-camera clock offset.** The wrist images are offset +4.0 ms
   from the head-cube poses. Synchronizing the camera clock (anchors
   interpolated strictly inside non-holdout segments) is the single largest
   gain. Controls: overwriting all holdout ground truth with NaN before
   calibration changes nothing (zero leakage), and reversing the offset to
   -4 ms makes pure CPU worse (22.9 mm) instead of better
   (`verify_tdcam_and_leakage.py`).

Gyro-predicted KLT tracking, a per-window gyro-bias state, and exact
rotation-coupled Jacobians add smaller gains. Results on the identical
12-window protocol: **Route F+ (hybrid) 16.88 mm**, 10/12 windows < 20 mm;
**Route F-CPU 19.43 mm**, under the bar with no neural network and no GPU.
Fully self-anchored (`route_f_self_anchored.py`, zero dataset poses):
in-head 15.6 mm (dataset cube) / 16.9 mm (100% self, pure CPU);
Local-13s world frame 19.3 mm; global world frame 24.8 mm, where the
remaining gap is measured to come from the dataset `Hw` poses' own
48–69 mm open-loop drift.

Run the winning configurations (CPU; the hybrid mode reads cached VGGT-1B
outputs from `WRIST_VGGT_CACHE` instead of running GPU inference):

```bash
export WRIST_WORK_DIR=/path/to/work-root     # holds self-anchored/vggt_cache for hybrid mode
export WRIST_ORCA_DIR=.                      # tgc_sampson.json location
export WRIST_OUT_DIR=.                       # result JSONs land here
$PY -u route_f_precision_viba.py --test-jacobians   # analytic Jacobian check
$PY -u route_f_tdcam_final.py                       # Route F+ 16.88 mm + Route F-CPU 19.43 mm
$PY -u verify_tdcam_and_leakage.py                  # NaN-poison + sign-reversal controls
```

Verification status: on 2026-12-14 the exact scripts in this package
(path-generalized copies) were clean-run in an empty directory on the lab
server; `route_f_tdcam_final.py` reproduced Route F+ **16.88 mm**
(10/12 windows, per-arm 16.29 / 18.80 / 16.71 / 15.72) and Route F-CPU
**19.43 mm** (7/12, per-arm 16.22 / 23.91 / 21.99 / 15.60), and the fresh
result JSON is identical to `reference/route_f_tdcam_final.json`
(916 values, 0 differences). The hybrid mode used the cached VGGT-1B
outputs, as designed; live VGGT inference was not re-run for this check.

Selection-bias asterisk (2026-12-14, fourth arm): the Route F configs above
were picked by scoring ~25 configurations on these same 12 holdout windows.
That is not data leakage — the NaN-poison test passes at full precision
(poisoned vs clean trajectories bit-identical, max |dp| = max |dR| = 0 on
all 72 window solves; `audit_leakage.py`) — but the headline numbers are
optimistic: on fresh non-holdout validation windows the frozen configs score
23.31 mm (F+) and 22.47 mm (F-CPU). The ±4 ms "sign-reversal proof" of the
camera clock offset also does not hold up as stated: on validation the hybrid
prefers 0 / -4 ms over +4 ms at Route F weights, and in the well-weighted
Route G regime the offset moves the result by ≤ 0.5 mm with -4 ms about as
good as +4 ms. The +4 ms offset is still supported by the independent
non-holdout Sampson sweep, but the 3.49 mm sign-reversal swing is an
artifact of under-weighting the IMU, not proof of a physical offset.

## Route G: validation-selected IMU weighting (2026-12-14)

A fourth independent run (Claude Code with the K-Dense Scientific Agent
Skills bundle) audited Route F, reproduced 16.88 / 19.43 mm exactly
(0 differing JSON leaves, trajectories identical to 0.0 m), and confirmed
zero data leakage — then found the selection bias described above and fixed
the underlying cause.

**Validation protocol.** 8 pseudo-holdout windows (`ep1`
`[75,225) [600,750) [1200,1350) [1800,1950)`, both grippers) carved only
from non-holdout frames, with ≥45-frame anchor flanks and 120-frame solver
margins that never touch a real holdout window; real and pseudo windows are
both NaN-poisoned before calibration. `ep2` cannot host pseudo windows (its
non-holdout gaps are ≤100 frames). Caveat: the `T_gc` calibration was fit on
`ep1` non-holdout frames, which include the pseudo windows; that slightly
flatters validation but does not bias the relative ranking between configs.

**Finding: the IMU was under-weighted ~20×.** Route F's accelerometer weight
`w_acc` = 700–850 corresponds to a per-frame accelerometer σ of about
1.1–1.3 m/s² (σ_a = 900/`w_acc` m/s²). Validation favours σ ≈ 0.045–0.075
m/s² (`w_acc` 12k–20k). The 0.44–0.65 m/s² non-holdout fit residual that
motivated the old weights is dominated by ground-truth finite-difference
noise (a ~0.3 mm pose jitter alone gives ~0.66 m/s²), not by IMU noise.
Above `w_acc` ≈ 40k the Huber-limited accelerometer factor overwhelms the
vision and the solve degrades sharply (validation 39–47 mm at 100k).

**Pre-registration.** Two configs were written down (`PREREGISTRATION.md`,
sha256 alongside it) before any new config was scored on the real holdout,
then run once: **Route G-CPU** (`td` +4 ms, `w_acc` 20000, no VGGT/GPU;
validation 12.74 mm) and **Route G+** (`td` 0 ms, `w_acc` 12000, cached
VGGT; validation 13.81 mm). Route G is the Route F solver with one number
changed; no solver code was modified.

**Results** (identical 12-window protocol): **G-CPU 13.90 mm**
(13.17 / 18.84 / 12.02 / 11.57 per arm; pooled 14.60; median 10.23;
10/12 < 20 mm; 0 teleports) and **G+ 14.24 mm**
(13.38 / 19.29 / 12.38 / 11.92; pooled 14.94; median 11.27; 10/12;
0 teleports). Pure CPU is now the best route. The old worst window
`ep1 B [300,450)` (severe occlusion) improves 29.87 → 12.46 mm (G+) /
36.98 → 13.41 mm (G-CPU). The validation pick was *not* the holdout optimum
(`w_acc` 8000 would report 12.86 / 13.26 mm); the headline is the
pre-registered numbers, and every `w_acc` from 2500 to 20000 beats Route F
in every mode and at every clock offset, so the gain is not a lucky pick.

**New failure window.** `ep1 B [1500,1650)` gets worse: 12.11 mm (F+) →
33.31 mm (G+) / 36.51 mm (G-CPU). Cause: a gyro-bridge tilt error (median
rotation error 5.6°, solver `|dg|` 1.2 m/s² vs ≤0.25 elsewhere) leaking
gravity into position through the now-strong accelerometer factor. A
post-hoc fallback rule would report ≈12.6 mm but is unvalidated and is
**not** claimed.

**Uncertainty.** Paired bootstrap over the 12 windows (20k resamples):
G-CPU − F-CPU = −5.04 mm pooled, 95% CI [−10.92, +1.17], 9/12 windows
improved; G+ − F+ = −2.16 mm, CI [−6.74, +3.37]; G-CPU − F+ = −2.50 mm,
CI [−6.81, +3.24], 11/12 improved. The CIs include 0 because of the single
failure window; 12 correlated windows cannot settle a 2–5 mm difference.
That applies to every route's claims in this package, including Route G.

Run it (pin BLAS threads — unpinned, the solver oversubscribes):

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export WRIST_VGGT_CACHE=/path/to/vggt_cache   # cached VGGT-1B outputs (hybrid mode)
export WRIST_OUT_DIR=.                        # pickles land here

# Validation grid (pseudo windows; hybrid rows need vggt_pseudo.py first, GPU)
$PY -u vggt_pseudo.py
for td in -4 0 4; do $PY -u val_route_f.py --windows pseudo --td $td; done
# ... wider w_acc grid via --configs / --tag, see PREREGISTRATION.md ...
$PY analyze_val.py val_pseudo_td*.pkl

# Pre-registered Route G runs on the real holdout (~3 min each, CPU)
$PY -u val_route_f.py --windows real --td 4 --configs cpu:20000 --tag _G_cpu
$PY -u val_route_f.py --windows real --td 0 --configs hyb:12000 --tag _G_hyb
$PY score_real.py val_real_td+4_G_cpu.pkl val_real_td+0_G_hyb.pkl
# -> G-CPU 13.90 mm, G+ 14.24 mm (reference/route_g_scores.json)

# Leakage audit (poisoned vs clean, -4 / 0 / +4 ms; ~55 min)
$PY -u audit_leakage.py
```

Note: `val_route_f.py` loads the cached VGGT outputs for every window even
in `cpu` mode (the alignment is computed but unused there), so
`WRIST_VGGT_CACHE` must point at a populated cache for both modes.

Verification status: on 2026-12-14 the exact scripts in this
package (path-generalized copies, together with the repo's existing
`route_*.py` modules and `tgc_sampson.json`) were clean-run in an empty
directory on the lab server. Route G-CPU reproduced **13.90 mm**
(13.898; per-arm 13.17 / 18.84 / 12.02 / 11.57; pooled 14.60; median 10.23;
10/12 < 20 mm) and Route G+ reproduced **14.24 mm** (14.242; per-arm
13.38 / 19.29 / 12.38 / 11.92; pooled 14.94; median 11.27; 10/12), and the
fresh score JSON is identical to `reference/route_g_scores.json`. The hybrid
mode used the cached VGGT-1B outputs, as designed; live VGGT inference
(`vggt_pseudo.py`), the pseudo-window validation grid, and the
`audit_leakage.py` audit were not re-run for this check — their numbers above
are the fourth arm's original run.

## Routes H and D: online VCE + joint self-calibration (2026-12-14/15)

Four further independent arms (A–D) attacked Route G's failure window
`ep1 B [1500,1650)` (36.51 mm G-CPU / 33.31 mm G+). All design choices were
made on strictly non-holdout validation (24 natural `ep1` windows,
`NAT-24`, plus synthetic tilt/gravity-leak stress suites, with all real
holdout frames NaN-poisoned before calibration), and each arm's config was
pre-registered with SHA-256 hashes before its single real-holdout run.

**Arm B (negative, 13.33 mm)** repaired the gyro bridge / estimated
orientation as a state and showed the premise was wrong: the bridge is
fine on the failure window (median rotation error 2.04°); the BA itself
pushes rotation to 5.59° because the accelerometer weight is too strong
there. Its pre-registered config still left the failure window at
33.44 mm. **Arm C (13.22 mm)** jointly self-calibrated camera/IMU clocks
and the IMU lever arm in a non-holdout BA (`joint/tight/20000`,
pre-registered; failure window 24.61 mm) and found the IMU offset `ti`
rock-solid (+4.24 to +4.34 ms across folds) while the camera clock `tc`
is poorly identified (−1.50 to +8.05 ms, sign-flipping on gripper B).

**Route H (Arm A): online Förstner VCE.** Instead of a tuned constant
`w_acc`, the accelerometer weight is estimated online inside the
Schur-complement VI-BA: exact accelerometer redundancy
`r_eff = 3L − tr(A_red⁻¹ N_acc)`, effective accel noise from the BA
residuals plus a DC gravity-leakage MSE term (excess `δg` vs local
non-holdout flank gravity), calibrated against track-correlated visual
noise (`γ_vis = 1.5`, `dg_coeff = 1.0`, `w` clipped to [500, 25000]).
Clean windows self-select `w ≈ 11k–16k`; the tilt-corrupted failure
window automatically drops to `w = 3,338`, unwinding its rotation error
5.59° → 1.11°. Pre-registered result: **H-CPU 11.87 mm** (13.41 / 9.47 /
11.12 / 13.50 per arm; pooled 11.73; 11/12 < 20 mm; failure window
**8.52 mm**; 0 teleports) and **H+ 11.72 mm** (cached VGGT; 12/12 < 20 mm,
worst 18.89 mm). NaN-poisoned vs clean trajectories are bit-identical
(`max|Δp| = max|ΔR| = 0`).

**Route D (Arm D = A + C): the final combination.** Arm C components were
adopted or rejected one by one on `NAT-24` + stress suites, then locked
(`PREREGISTRATION_D.md`) before the single holdout run:

- **Adopted:** Arm C calibration BA with **fixed camera clock
  `tc = +4.0 ms`, free IMU offset `ti` and free lever arm `t_gi`**
  (`C_fixcam4_joint`; `ti` lands at +4.26 to +4.32 ms on the real
  episodes) — −0.57 to −0.69 mm on `NAT-24` under both hand-eye modes.
- **Adopted:** boundary accelerometer factors **`edge045`**
  (`σ = 0.45 m/s²` at `t = −1` and `t = L`, excluded from the interior
  VCE redundancy so the variance estimator stays unbiased) — −0.64 to
  −0.70 mm independently, additive with the calibration
  (−1.18 to −1.39 mm combined, 22–23/24 windows improved).
- **Adopted:** window span clipping against adjacent holdout windows
  (affects `ep2` only).
- **Rejected:** free camera clock `tc` (poorly identified; regresses the
  gravity-leak stress suite and hybrid validation), tighter
  `gyro_sigma` (0.05°/0.025° blows up high-tilt windows), and Arm C's
  `tight`/`early_6dof` schedule. Post-hoc holdout ablations confirm each
  rejection (+0.123 mm for free `tc`, +0.701 mm for `tight`).

**VCE–calibration absorption.** Under H-CPU, unmodelled lever/timing
mismatch inflates the interior accel residual `σ_a,VCE` by ~10%, which
VCE partially absorbs by lowering clean-window weights. Arm C's
calibration lowers `σ_a,VCE` on 11/12 holdout windows (median
0.248 → 0.224 m/s²), so VCE automatically raises clean-window weights
(median `w` 11,584 → 12,804) while keeping the failure window sharply
downweighted (`w = 3,415`, `σ_a,VCE = 0.706 m/s²`). Calibration alone is
therefore a modest holdout gain; paired with `edge045` it unlocks the
full improvement.

**Results** (identical 12-window protocol, single pre-registered run):
**D-CPU 11.515 mm** (12.94 / 9.38 / 11.46 / 12.29 per arm; pooled
11.396; RMS 13.82; median 9.01; **11/12 < 20 mm**, the 12th window
`ep1 A [300,450)` at **20.04 mm**, improved from H-CPU's 21.68; failure
window `ep1 B [1500,1650)` **8.38 mm**; 0 teleports, peak speed
1.0305 m/s) and **D+ 11.389 mm** (cached VGGT hybrid, identical
calibration and VCE; 12.87 / 9.61 / 11.09 / 11.99; pooled 11.339;
**12/12 < 20 mm**, worst window 17.52 mm; failure window 9.05 mm;
0 teleports). Pure CPU now beats the previous hybrid H+ (11.72 mm).
Zero holdout leakage verified to machine precision: toggling all 1,800
holdout poses between NaN and clean GT yields bit-identical trajectories
(`max|Δp| = max|ΔR| = 0`).

**Uncertainty, stated honestly.** D-CPU − H-CPU is −0.359 mm (4-arm) with
exact episode-stratified wrist-paired block-bootstrap 95% CI
**[−0.651, −0.067] mm** (1,024 resamples, excludes zero), while the
unstratified 12-window pooled difference is −0.334 mm with 95% CI
**[−0.795, +0.063] mm** (crosses zero slightly; 7/12 windows improved,
worst single-window regression +0.48 mm). Six start times in two episodes
cannot fully settle a sub-millimetre contrast; the non-holdout `NAT-24`
gain (−1.18 to −1.39 mm, 22–23/24 improved, CIs excluding zero) is the
decisive evidence. D+ − H+ is −0.330 mm (block CI [−0.591, −0.070];
12-window CI [−0.592, +0.188]).

Run them (pin BLAS threads — unpinned, the solver oversubscribes; the
hybrid modes read cached VGGT-1B outputs from `WRIST_VGGT_CACHE`, they do
not run live GPU inference; note the import chain still loads the VGGT
checkout via `route_d_vggt_gyro_ba.py`, so `WRIST_VGGT_ROOT` must point at
a checkout even for the pure-CPU modes, but no GPU is used):

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export WRIST_VGGT_CACHE=/path/to/vggt_cache   # cached VGGT-1B outputs (hybrid modes)
export WRIST_OUT_DIR=.                        # pickles / summary JSON land here

# Route H (Arm A): pre-registered H-CPU + H+ (~7.5 min, CPU)
$PY -u run_real_holdout.py
# -> H-CPU 11.87 mm, H+ 11.72 mm (reference/route_h_scores.json)

# Route D (Arm D): pre-registered D-CPU + D+ + leakage check (~9.5 min, CPU)
# Refuses to overwrite an existing real_prereg_D.pkl; run in a fresh directory.
$PY -u run_real_holdout_d_verified.py
# -> D-CPU 11.515 mm, D+ 11.389 mm (reference/route_d_cpu_scores.json)
```

The NAT-24 validation/attribution scripts and caches behind the Arm A–D
selection decisions are not in this package (the validation caches alone
are ~200 MB–2.8 GB); the pre-registration files record the selected
configs and the validation numbers they were chosen on, and the runners
above reproduce the headline holdout numbers end to end from the public
data. Bootstrap CIs against prior routes additionally need those routes'
result pickles (`WRIST_REF_PICKLE_DIR` / `WRIST_ARM_A_DIR` /
`WRIST_ARM_C_DIR`); without them the runners skip that block and still
report the headline scores.

Verification status: on 2026-12-15 the exact scripts in this
package (path-generalized copies, together with the repo's existing
`route_*.py` modules and `tgc_sampson.json`) were clean-run in an empty
directory on the lab server (`run_real_holdout_d_verified.py`, BLAS
threads pinned to 4, `CUDA_VISIBLE_DEVICES=""`). Route D-CPU reproduced
**11.515 mm** (per-arm 12.9376 / 9.3757 / 11.4551 / 12.2918; pooled
11.3956; 11/12 < 20 mm; failure window 8.379 mm) and Route D+ reproduced
**11.389 mm** (11.3888; 12/12 < 20 mm), the NaN-poison leakage check was
bit-identical (`max|Δp| = max|ΔR| = 0`), and the fresh summary JSON
matches `reference/route_d_cpu_scores.json` on 302 of 303 values — the
only difference is the `utc_done` timestamp. The hybrid mode used the
cached VGGT-1B outputs, as designed; live VGGT inference was not re-run
for this check. The Route H runner (`run_real_holdout.py`) and the
NAT-24 validation/attribution runs were not re-run for this check —
their numbers above are the Arm A / Arm D original pre-registered and
validation runs (the D bootstrap CIs in the clean run did use the
original Route H result pickle).


## Route K: unused-information integration (2026-12-15)

An audit arm (Arm J, `reports/ARM_J_SUMMARY.md`) systematically checked
every Starpilot dataset family on disk at file-content level for signals
the pipeline had never used, after the fixed-cell depth videos had sat
unnoticed for weeks. It found, among others: per-frame hardware
auto-exposure timestamps (true exposure midpoint +7.47 ms, swinging
5.1–6.2 ms inside single holdout windows, vs the assumed constant
`tc = +4.0 ms`); public 1920×1200 unblurred wrist videos (the pipeline
had run on 640×400 AV1 with 52–66% privacy-blur corruption); and
cross-gripper ArUco cube visibility (wrist A sees gripper B's cube on
12.1% of `ep2_A` frames, including inside holdout windows) with exact
cube geometry in `cube_models.json` / finger tags in `markers.json`.

Arm K integrated these on top of Route D as a validation-only ablation
ladder (`NAT-24` + tilt stress suite), locked the config
(`PREREGISTRATION_K.md`, SHA-256) and ran the real holdout once:

**Route K-CPU: 9.658 mm** (10.52 / 7.92 / 10.36 / 9.83 per arm; pooled
9.512; RMS 11.60; median 7.70; **12/12 windows < 20 mm**, worst
`ep2_B [100,250)` 15.75 mm; previous worst window `ep1_A [300,450)`
20.04 → 13.12 mm; failure window `ep1_B [1500,1650)` **5.56 mm**;
0 teleports; dual-hand NaN-poison leakage bit-identical). That is
−1.857 mm vs D-CPU (block-bootstrap 95% CI [−3.010, −0.719];
12-window CI [−3.106, −0.753]; 11/12 windows improved) and −1.730 mm
vs the D+ VGGT hybrid — pure CPU beats the hybrid.

**Attribution, honestly:** the drivers are not the two headline audit
finds. #1 is the **finger-tag automatic crop mask** (≈−1.4 mm on
holdout): the hardcoded `MASK_X` cut 73 px of usable workspace on
gripper A and leaked own-finger tags at x ∈ [423, 470] on gripper B.
#2 is **cross-gripper cube `t_gc` refinement** (≈−0.9 mm): non-holdout
cube PnP exposed a 12–16 mm translation bias in the Sampson hand-eye
calibration and brought both wrists to 1–2 mm physical symmetry;
inside-gap cube anchors add a further small gain and cut worst-case
tilt-stress error 33.55 → 21.89 mm. Per-frame exposure timing and
1920p-clean tracking are each positive standalone (−0.23 mm on the
Route D baseline; ArUco detection hits up 4.3× at native 1920p) but
marginally negative inside the full pipeline (+0.13 / +0.10 mm
leave-one-out) — kept because validation selected them, reported as
measured. Native-1920p feature tracking failed plainly on validation
(+2.35 mm) and was rejected before pre-registration.

**Frozen check on unseen ep0 — negative, root-caused.** Frozen Route
K-CPU scores **48.340 mm** on `mobile_umi_test` ep0, far worse than
frozen Route D (25.618 mm). Two verified causes, both in calibration,
not tracking: (1) widening the auto-mask tripped a discontinuous
pair-selection threshold in the upstream single-episode hand-eye fit,
discarding most calibration pairs and collapsing `t_gc`; (2) even with
all pairs restored, ep0_A's widened mask admits the moving grasped
cardboard box into the epipolar fit. Supplying ep1's cross-cube-refined
**rig-level `T_gc`** to the frozen K pipeline (labelled post-hoc
diagnostic) cuts ep0 to **20.865 mm** — better than Arm F's exploratory
ceiling — confirming that rig-level calibration, never single-episode
Sampson fits, is the decisive prerequisite for cross-take
generalization. Per-episode numbers, no pooled Route K claim:
`mobile_umi_test_3` 9.658 mm (12 windows); ep0 frozen 48.340 mm /
rig-transfer 20.865 mm (6 windows).

**Reproduction scope:** Route K solver code is **not packaged in this
repo yet** (it depends on the 1920p videos, exposure logs and
path-generalization work); the numbers above are the arm's original
pre-registered run, with scores in `reference/route_k_scores.json` —
not a clean-directory re-run of packaged code. Routes D/H/G/F remain
clean-checkout reproducible as documented above.

## Generalization and limits (arms E–H, 2026-12-15)

Four follow-up arms tested whether Route D and its online-VCE component
generalize beyond `mobile_umi_test_3`. Short version: **the VCE component
transfers to a second UMI-class rig and recovers the same failure mode
there; it does not help on clean drone VIO; and absolute accuracy on an
unseen Starpilot episode is limited by per-episode calibration quality,
not by the tracking algorithm.** Full summaries with provenance are in
`reports/ARM_E_SUMMARY.md` … `reports/ARM_H_SUMMARY.md`. The E–H solver
code is **not** packaged in this repo yet — the numbers below are the
arms' original pre-registered runs, not clean-directory re-runs of
packaged code (unlike Routes D/H/G/F above).

**Arm F — unseen episode (the hard one).** A third public mobile-rig
episode exists on disk: `mobile_umi_test` ep0 (recorded 2026-10-06,
3 days before `mobile_umi_test_3`, never used for any design decision).
Frozen Route D-CPU, zero re-tuning, 6×5 s windows: **25.618 mm**
(ep0_A 32.80 / ep0_B 18.44; 3/6 windows < 20 mm; 0 teleports) — it does
**not** hold the 20 mm line on that take. Pooled across all three public
episodes (ep0+ep1+ep2, 18 windows): **16.22 mm, 14/18 < 20 mm**.
Cross-episode CV within `mobile_umi_test_3` (calibrate on ep1, test ep2
and vice versa, zero target-episode calibration): **13.610 mm**, 11/12
< 20 mm. The relative ranking holds on ep0 — every frozen route degrades
together to 25.6–26.9 mm and D-CPU stays first — and the hardware
parameters generalize (estimated IMU clock offset +4.14/+4.25 ms vs
+4.26–4.32 ms on `mobile_umi_test_3`; lever-arm recovery automatically
resolves gripper B's 180° cube flip). Root causes of the gap, quantified:
short/low-excitation episodes make single-episode hand-eye calibration
drift 40–65 mm; low tilt diversity (8.3° median on ep0_A) lets gravity
leak into the accelerometer bias (1.17 m/s²); a fixed gripper crop mask
misses a protruding finger; and part of ep0 is a genuine monocular
scene floor (~22 mm: wrist camera pointed at a blank ceiling / distant
hallway). Exploratory fixes for the first three bring ep0 to ≈22 mm.
**Revised claim boundary: 11.515 mm (Route D; 9.658 mm Route K) is the
number on well-calibrated episodes; across all three public episodes
the pooled Route D mean is 16.22 mm; on short or low-excitation takes,
calibration quality is the bottleneck** — Route K's frozen ep0
regression and rig-`T_gc` transfer diagnostic (48.340 → 20.865 mm, see
"Route K") sharpen exactly this point.

**Arm H — second UMI-class rig (TRUMI).** On the public TRUMI pilot
dataset (GoPro 13 Max Lens wrist cameras, 200 Hz GPMF IMU; component
ablation against the ORB-SLAM3 reference trajectory, not mocap ground
truth), pre-registered online VCE scores **14.43 mm** on 10 held-out
5 s windows vs **15.52 / 16.06 mm** for tuned fixed weights and
**12.60 mm** for the per-window oracle. The same failure mode appears
and is recovered: the blowup window `demo_L [1200,1350)` goes
45.81 → **26.85 mm** under VCE (oracle 24.70). Honest limits: n=10
windows, bootstrap CIs cross zero, reference is SLAM not mocap, ~90% of
the gain is automatic weight-level adaptation and ~10% per-window
timing, and one low-parallax window regresses.

**Arm G — EuRoC (clean VIO negative).** On EuRoC MH_02–05 (tuning on
MH_01 only, pre-registered), online VCE **loses**: ATE RMSE
**0.097302 m** vs fixed tuned weight **0.089945 m** vs oracle
**0.077987 m**, losing on all four held-out flights. A diagnostic
variant wins only by choosing a lower weight level, not by timing.
Interpretation: VCE's value is specific to gyro-bridge tilt corruption
in UMI-class handheld rigs; on clean visual-inertial odometry with no
such corruption, adaptivity only adds variance. **The method claim is
UMI-rig-specific, and now has data on both sides of that boundary.**

**Arm E — head–wrist shared landmarks (negative).** Coupling head and
wrist landmarks on top of Route D: pre-registered **11.562 mm** vs
D-CPU 11.515 mm — no net gain. Dataset `Hw` drift poisoning is real and
was neutralized by local anchoring, but FOV non-overlap leaves too few
shared landmarks; even an oracle matcher ceilings at 11.109 mm. Not
adopted.

## Scope: what this does NOT prove

- **Gap-bridging vs self-anchored.** The 16.9/19.4 mm headline numbers
  anchor to dataset `Hw` poses outside each holdout window. Fully
  self-anchored, the pipeline clears the bar in the head frame
  (15.6–16.9 mm) and under local 13 s alignment in the world frame
  (19.3 mm); under one global alignment it scores 24.8 mm against the
  drifting dataset `Hw` reference (48–69 mm open-loop drift), which no
  globally consistent tracker can match without reproducing that drift.
- **Fixed-cell datasets are a no-go on current data.** The 20 fixed-cell
  YAMGripper / `umiSample` datasets need three inputs from Starpilot (wrist
  intrinsics; ≥200–300 Hz raw IMU; 16-bit metric depth or calibrated
  base-camera extrinsics) before Route D+ can run there. This package covers
  the mobile rig only.
- **Worst window.** Route G's worst window was `ep1 B [1500,1650)`
  (gyro-bridge tilt error): 33.3 mm (G+) / 36.5 mm (G-CPU). Online VCE
  (Routes H/D) recovers it to 8.52 / 8.38 mm (CPU), Route K to 5.56 mm.
  Route K-CPU's worst window is `ep2_B [100,250)` at 15.75 mm (12/12
  under the bar on `mobile_umi_test_3`); Route D-CPU's worst was
  `ep1 A [300,450)` at 20.04 mm. The headline numbers are means over
  12 windows on well-calibrated episodes, not per-window or
  per-episode guarantees — frozen on unseen ep0 the same pipeline
  scores 25.618 mm (Route D) / 48.340 mm (Route K, root-caused above).

## Citation

```bibtex
@misc{shang2026wrist,
  author       = {Shang, Bo},
  title        = {Wrist Tracking Under 20 mm on the Mobile Rig: A
                  Reproducible Diagnosis, Baseline, and Evaluation
                  Protocol for UMI-Style Hand Tracking},
  year         = {2026},
  howpublished = {\url{https://github.com/cnpcshangbo/wrist-20mm-mobile-rig}},
  note         = {Paper draft targeting CoRL 2027; code and
                  pre-registered reference scores in this repository}
}
```

## License

MIT — see [LICENSE](LICENSE). The license covers this code only, not the
Starpilot data (see Data access above).

## Provenance

Produced 2026-12-11 by an Antigravity agent (Gemini 4 Neon) inside Orca on
an RTX 5090 server, in about an hour from brief to written report, with zero
GPU training runs. The full write-up is `WRIST_20MM_ORCA_REPORT.md` (shared
with Starpilot 2026-12-11) and the paper draft *"Wrist Tracking Under 20 mm
on the Mobile Rig"* (CoRL 2027 target). Every number in the paper draft was
checked against the result JSONs in `reference/` and the dense-VO score file.
Route F was derived 2026-12-12 by a third Antigravity run with the Google
DeepMind Science Skills bundle loaded (about 2.25 hours), briefed to audit
Route D+ before building anything; it reproduced D+/C-v1 to 0.00 mm, then
produced Route F. Its assessment of the skills bundle: modest on ideas,
decisive on rigor, zero on domain robotics tooling; the literature-search
skills directly triggered two winning changes (gyro-predicted KLT and
camera/pose temporal alignment). Route G was derived 2026-12-14 by a fourth
run (Claude Code with the K-Dense Scientific Agent Skills bundle, 177
skills), briefed to audit Route F: it reproduced Route F exactly, found the
selection bias via a fresh validation protocol, and produced Route G by
re-weighting the IMU under pre-registration. Its assessment of that bundle:
zero on domain tooling, weaker than "modest" on ideas (literature retrieval
changed no number), and decisive on rigor — the
`scientific-critical-thinking` skill's selection-bias checklist is what
turned "re-run and confirm" into the validation protocol. Routes H and D
came from four further arms run 2026-12-14/15 against Route G's failure
window, each pre-registered before its single holdout run: Arm A (online
Förstner VCE → Route H, 11.87 mm), Arm B (gyro-bridge repair, negative,
13.33 mm — it identified the over-strong accelerometer weight, not the
bridge, as the failure cause), Arm C (joint camera/IMU-clock and
lever-arm self-calibration, 13.22 mm; its `inputs_c.py` / `inertial.py` /
`graph.py` / `bridge.py` / `refinement.py` are included here because
Route D depends on them), and Arm D (the A+C combination → Route D-CPU
11.515 mm / D+ 11.389 mm, adopting Arm C's fixed-`tc` calibration and
`edge045` boundary factors and rejecting its free `tc` and `tight`
schedule on validation evidence). Arms E–H (2026-12-15) tested
generalization (shared landmarks, unseen episode, EuRoC, TRUMI; see
`reports/`). Arm I inverted the fixed-cell JET depth videos (relative
geometry recoverable, fixed-cell 20 mm still no-go), Arm J audited all
on-disk dataset families for unused information, and Arm K integrated
Arm J's finds into Route K-CPU (9.658 mm, pre-registered; frozen ep0
regression root-caused to single-episode calibration, rig-`T_gc`
transfer 20.865 mm).
