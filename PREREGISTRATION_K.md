# Pre-Registration — Arm K Integration (Route K-CPU)

**Date:** 2026-12-15 · **Scratch:** `~/starpilot/arm-k-integration/`  
**Status:** LOCKED BEFORE ANY REAL-HOLDOUT RUN ON `mobile_umi_test_3` OR FROZEN CHECK ON `ep0`.

## 1. Selection Basis (Strictly Non-Holdout `ep1` `NAT-24` + `S-Leak`)

All design choices were evaluated strictly on Arm A/D's 3-fold `NAT-24` non-holdout `ep1` validation suite (24 windows: `fold1_core`, `fold2_hi`, `fold3_alt` × grippers A, B; all 4 real holdout windows + all 4 fold pseudo windows NaN-poisoned on BOTH grippers before every step) plus the `S-Leak` (`7.5°` persistent gravity leak) safety suite:

- **L0 (`D_baseline`):** `13.449 mm` (`Max 25.53 mm`, `S-Leak 16.932 mm`, `S-Leak Max 27.58 mm`) — exact parity with Arm D (`13.45 mm`).
- **L1 (`+exposure` — exact per-frame exposure midpoint `tc_ms[k]` + non-uniform Forster stencil):** `13.281 mm` (`−0.168 mm`, `15/9` W/L; Gripper B `11.53 → 11.01 mm`; LOO on top of `640_clean+am20`: `−0.133 mm`, `Max −1.54 mm`). **ADOPTED.**
- **L2 (`+1920p` unblurred wrist videos — resolution justification):**
  - `640_clean` (`1920×1200 → 640×400 INTER_AREA` anti-aliased downscale for KLT/SIFT tracking + native `1920×1200` for ArUco detection): `13.306 mm` standalone (`−0.144 mm`), `13.254 mm` cumulative, **`−0.473 mm` LOO** on top of `exp+am20` (`11.192 → 10.719 mm`, `Max 25.07 → 20.28 mm`), and doubles ArUco cross-cube detections (`89 → 161`). **ADOPTED.**
  - `960_clean` (`1920→960`): `13.551 mm` (`+0.101 mm`, `12/12` W/L). **REJECTED.**
  - `1920_full` (native `1920×1200` KLT/SIFT tracking): `15.803 mm` (`+2.353 mm`, CI `[+0.083, +5.024]`, `9/15` W/L, `Max 35.95 mm`). **REJECTED.**
- **L3 (`+finger-tag automatic mask` replacing hardcoded `MASK_X`):**
  - `margin = 20 px` (`p10(x_min_640) − 20` on stationary right-edge own-finger tags): **`11.358 mm`** standalone (`−2.091 mm`, CI `[−3.787, −0.697]`), **`10.719 mm`** cumulative (`−2.730 mm`, CI `[−4.521, −1.148]`, `Max 20.28 mm`). Beats `margin = 30` (`10.913 mm`) and `margin = 45` (`11.810 mm`). **ADOPTED.**
  - Dynamic per-frame opposite-cube box masking (`K3b_dynmask_only`): `13.614 mm` (`+0.164 mm`, `Max 33.53 mm`). **REJECTED.**
- **L4/L5 (`+cross-gripper ArUco cube anchors`, `cube_models.json`, `s = 70.0 mm`, closed-form known-rotation 4-corner linear PnP):**
  - Non-holdout cross-cube `t_gc` refinement (`cc_tgc`, strictly on `~hold & ps_A==1 & ps_B==1`): **`10.516 mm`** (`−0.203 mm` incremental over L3a; corrects Orca `t_gc`'s `12–16 mm` mismatch to `3.4–3.8 mm` MAD). **ADOPTED.**
  - Inside-gap Strict Dual-Holdout Pass-2 coupling (`sigma_cc = 0.025 m`, Huber `0.035 m`, ZERO holdout GT from either hand): **`10.433 mm`** (`−3.016 mm` vs D baseline, 95% CI `[−4.963, −1.321] mm`, `Max 20.70 mm`, `Core 8.62 / Fold2 12.37 / Fold3 10.31`, `S-Leak 11.699 mm` vs D `16.932 mm`). Selected over `sigma_cc = 0.015 m` (`10.432 mm`, `Max 21.58 mm`) for tighter worst-window bound (`−0.88 mm` lower Max) and better physical match to dual-holdout opposite-hand uncertainty. **ADOPTED.**

## 2. Locked Pre-Registered Configuration (`Route K-CPU` = `L5_FULL_tgc_dual_s25`)

- **Base solver:** Exact Arm D Online Förstner VCE-MSE (`C_fixcam4_joint`, `edge_sigma_mps2 = 0.45`, `span_clip = True`, `gamma_vis = 1.5`, `dg_coeff = 1.0`, `combine_dof36 = "dof6"`, `w_min = 500`, `w_max = 25000`, `gyro_sigma_deg = 0.15`, `early_6dof = False`, 100% Pure CPU, zero GPU/VGGT).
- **Exposure timing:** Exact per-frame exposure midpoint `tc_ms[k] = 0.5 * (exposure_end_us - exposure_start_us) / 1000.0` from `logs/recording/{dev}_frames.csv` + `synced_frames.csv` + `calibration/sync.json`, with `GraphPerFrameTC` (`x[0] = 0.0` fixed), exact non-uniform Forster triangular-kernel preintegration, and exact non-uniform second-difference stencil in flank estimation and BA.
- **Video resolution:** `640_clean` (`1920×1200` unblurred H.264 downsampled via `cv2.INTER_AREA` to `640×400`) for KLT/SIFT tracking; native `1920×1200` for `DICT_4X4_50` ArUco cube and finger-tag detection.
- **Automatic finger-tag mask:** `mask_x_640 = clip(round(p10(x_min_640) - 20), 300, 520)` computed from stationary right-edge own-finger detections (`id ∈ {20,22,24}` for A, `{21,23,24}` for B; `x_center_640 > 380`, rightmost up-to-2 per frame); fallback to `ra.MASK_X[grip]` if `< 5` detections. No dynamic opposite-cube box masking.
- **Cross-gripper ArUco cube anchors (`cube_models.json`, `s = 0.070 m`):**
  - Rig hand-eye translation `t_gc`: `ep1` non-holdout (`~hold_ep1 & ps_A==1 & ps_B==1`) known-rotation 4-corner linear PnP refinement `ext["tgc"] = ext_orca["tgc"] + d_tgc_cc` (applied as rig `T_gc` to both `ep1` and `ep2`, matching Arm D's rig `orca` protocol).
  - Inside-gap anchors: **Strict Dual-Holdout Pass-2 coupling** (`cc_mode = "dual"`, `sigma_cc_m = 0.025`, `cc_huber_m = 0.035`, `max_reproj_640 = 5.0 px`, `0.08 < depth < 0.65 m`), using ONLY the opposite gripper's Pass-1 estimated trajectory (ZERO holdout GT from either hand!).

## 3. Evaluation & Leakage Verification Protocol

1. **Single pre-registered real-holdout run** on `mobile_umi_test_3` (`ep1` 4×5s + `ep2` 2×5s × 2 arms = 12×5s = 1,800 frames), identical scoring to Arm D (`4-arm mean`, `ps==1`, `pooled`, `RMS`, `median`, `<20 mm`, `ep1_B [1500,1650)`, `teleports`), paired bootstrap CIs vs Arm D (`11.515 mm`), H-CPU, Arm C, G-CPU, F-CPU.
2. **Bit-identical Dual-Hand Zero-Leakage Check:** Toggling ALL 1,800 real holdout poses across BOTH grippers A & B simultaneously between `NaN` and clean GT (while keeping non-holdout `ps != 1` frames consistently `NaN`) MUST yield `max|Δp| == 0.000e+00 m` and `max|ΔR| == 0.000e+00`.
3. **Frozen-Config Check on `mobile_umi_test` (`ep0`, 6×5s = 900 holdout frames):** Identical locked parameters (with per-episode `ic.handeye` required by `ep0_B`'s 180° cube flip, matching Arm F's frozen protocol, and zero `cube_models.json` cross-cube hits in `ep0` gaps) + bit-identical zero-leakage check vs Arm F's `25.618 mm`.
4. **Post-hoc transparency ablations** (run strictly AFTER sealing `real_prereg_K.pkl`, clearly labelled post-hoc, NOT for headline) to verify per-step attribution on holdout and single-hand-occlusion diagnostic.
