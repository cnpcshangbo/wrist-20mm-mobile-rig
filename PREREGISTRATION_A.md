# Pre-registration (Arm A: Adaptive IMU Weighting)

**Written BEFORE any real-holdout evaluation run:** 2026-12-14T21:15:00-05:00
**Zero real-holdout access:** All design choices, ablations, and parameter selections were conducted strictly on `ep1` non-holdout validation windows (24 natural 5 s windows across 3 folds + 32 synthetic tilt/gravity-leakage stress windows on `fold1_core`), with all real-holdout frames NaN-poisoned before any calibration or track building.

## Selection Rule
Argmin of mean absolute world-frame position error (mm) across all 24 natural `ep1` non-holdout validation windows (`NAT-24`: `fold1_core` 8 + `fold2_hi` 8 + `fold3_alt` 8), subject to non-regression on the persistent gravity-leak stress suite (`Stress-Leak`, 7.5° sustained tilt reproducing `|δg| ≈ 0.85–1.36 m/s²`), among principled online-estimated / adaptive weighting methods (no fixed constant `w_acc`, no hard `|δg|` fallback threshold).

## Selected Method: Unified Online Förstner VCE-MSE VI-BA (`online_vce_solver.py::solve_online_vce`)
1. **Non-holdout flank initialization (Stages 0–1, `dof=3`):** Estimate local flank gravity `gw_loc` and trimmed (<3 m/s²) flank accel RMS `flank_rms_loc` strictly on non-holdout frames in `[ws, we)`. Set initial safe weight `w_init = clip(2.0 / (flank_rms_loc * dt^2), 1000, 5000)`.
2. **Online Förstner / MacKay VCE with DC Gravity-Leakage MSE (after Stage 1, Stage 2, and Stage 3a):**
   - Exact Schur-complement accelerometer redundancy: `r_eff_acc = max(3*L - tr(A_red^{-1} N_acc), 3.0)`
   - Effective accel noise (AC VCE variance + DC excess gravity-leakage squared bias):
     `sigma_a_mse = sqrt(SSE_acc / r_eff_acc + dg_coeff * ||delta_g + (g_w - gw_loc)||^2)` with `dg_coeff = 1.0`
   - Track-correlated effective visual pixel noise:
     `sigma_vis_eff = gamma_vis * sqrt(N_obs / N_pts) * sigma_vis_px` with `gamma_vis = 1.5`
   - Online weight update:
     `w_vce = clip(sigma_vis_eff / (sigma_a_mse * dt^2), 500.0, 25000.0)`
3. **Final 6-DoF refinement (Stage 3b):** Re-triangulate (`max_px_init=4.0`) at the Stage-3a tilt-corrected `(c, R_C)` and run 6-DoF Schur BA at `w_final = w_3` (`combine_dof36 = "dof6"`).

## Pre-registered Configurations (to be run ONCE on the 12 real holdout windows)
All non-VCE solver knobs frozen at Arm 3 / Arm 4 Route G values: `proj_mode="pinhole"`, `huber_acc_mps2=2.0`, `w_dg_sigma=1.0`, `use_rot_grav_jac=True`, `use_delta_bg=True`, `cauchy_scale=1.0`, `gyro_klt_fixed=True`, Orca `T_gc`.

1. **Primary — Route H-CPU (Pure CPU, zero VGGT/GPU):**
   - `td_cam = +4.0 ms`, `progressive_stage0 = True`, `vggt_step_sigma_m = 0.0`
   - `gamma_vis = 1.5`, `dg_coeff = 1.0`, `combine_dof36 = "dof6"`, `w_min = 500.0`, `w_max = 25000.0`
   - Validation (`NAT-24`): **14.57 mm** (`Core(8)=12.77`, `Fold2(8)=16.67`, `Fold3(8)=14.28`, `19/24 < 20 mm`, `MaxNat=27.90 mm`), vs Route G-CPU (`w=20000`) 18.32 mm (`15/24 < 20 mm`, `MaxNat=49.05 mm`), best fixed constant (`w=8000`) 15.72 mm, and best warm-start fixed ablation (`A_ws_w8000`) 14.73 mm.
   - Stress suites: `S-Uni=24.99 mm` (vs 31.36 G-CPU), `S-Bip=27.86 mm` (vs 38.53 G-CPU), `S-Leak=17.73 mm` (vs 25.66 G-CPU; median `w` automatically drops from 8,995 to 2,611).

2. **Secondary — Route H+ (Cached VGGT Hybrid):**
   - Exact same VCE parameters (`gamma_vis = 1.5`, `dg_coeff = 1.0`, `combine_dof36 = "dof6"`, `w_min = 500.0`, `w_max = 25000.0`), `td_cam = +4.0 ms`, `progressive_stage0 = False`, `vggt_step_sigma_m = 0.035`.
   - Validation (`Core(8)`): **13.27 mm** (vs Arm 4 `hyb td+4 w12k` 14.12 mm, `hyb td0 w12k` 13.81 mm).

## Reporting Commitment
- Route H-CPU's single pre-registered real-holdout 4-arm mean error (mm) and `ep1_B [1500,1650)` error will be reported as the headline result regardless of outcome.
- NaN-poison verification (poisoned vs clean trajectories = bit-identical `max|dp| = 0, max|dR| = 0`) will be run on the real holdout.
- Any post-hoc sensitivity runs (e.g., `V_g1.0_dg033_d6` zero-free-parameter check or `A_ws_w8000` ablation) will be strictly separated and explicitly labelled as post-hoc sensitivity / ablation analysis, never used for selection.
