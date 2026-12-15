# Pre-Registration — Arm D (A+C Combination: Online VCE + Joint Self-Calibration)

**Timestamp (UTC):** Locked prior to the single real-holdout evaluation (see `PREREGISTRATION_D.sha256`).
**Dataset & Protocol:** `mobile_umi_test_3`, 12×5 s real holdout windows (1,800 frames), mean absolute world-frame position error (mm), equal 4-arm mean (`ep1_A, ep1_B, ep2_A, ep2_B`), no post-hoc Sim(3), all calibration/anchors strictly from `~hold & ps==1` frames with NaN-poison leakage verification (`max|Δp| == 0`, `max|ΔR| == 0`).

---

## 1. Selected Configuration (Strictly Chosen on Non-Holdout `ep1` Validation Only)

- **Identifier:** `D_combo` = **`C_fixcam4_joint` + `edge045` + Arm A Online Förstner VCE-MSE**
  - **Primary Route (`D-CPU`, 100% Pure CPU, no neural net, no GPU):** successor to Route H-CPU (`11.87 mm`).
  - **Secondary Route (`D+`, cached VGGT hybrid, identical calibration & VCE parameters):** successor to Route H+ (`11.72 mm`).

### Exact Adopted & Rejected Arm C Components (Validation Evidence)

1. **ADOPTED — Arm C Non-Holdout Calibration BA with Fixed Camera Clock (`C_fixcam4_joint`):**
   - Runs `arm-c-selfcalib/graph.py::Graph` strictly on `~hold & ps==1` non-holdout frames (all holdout & non-source-1 poses NaN-poisoned before matching or calibration).
   - **Fixed `tc = +4.0 ms`** (Route H / Arm 3 / Arm 4 camera clock offset).
   - **Jointly estimated:** continuous IMU clock offset `ti` (ms), 3D IMU lever arm `t_gi` (with Arm C's exact 8 mm prior centered on the opposite episode's Arm 3 M2 non-holdout lever), `R_gi`, `b_g`, `b_a`, `g_w` (no gyro gains, no hand-eye refinement; `Config(free=True, refine=False, gains=False)` with `{0: 4.0}` fixed).
   - **Hand-eye `T_gc`:** `orca-wrist-20mm/tgc_sampson.json` (`ep1_A`, `ep1_B`, transferred to `ep2`), fit strictly on `ep1 ~real_hold & ps==1`, identical to Route H-CPU so A vs A+C is strictly apples-to-apples.
   - **Why `tc` is fixed while `ti` and `t_gi` are estimated:** Across `NAT-24` validation folds, `ti` is rock-solid (`+4.24` to `+4.34 ms`, `±0.07–0.09 ms`) while `tc` is poorly identified (`-1.50` to `+8.05 ms`, flipping sign on gripper B). Freeing `tc` (`C_joint`) regresses worst-case natural error (`MaxNat 32.01 vs 25.26 mm` on `c_masked`), fails `S-Leak` (`18.16 vs 15.45 mm`), and fails `HybCore` (`13.62 vs 11.38 mm`). Fixing `tc=+4.0 ms` and estimating `(ti, t_gi, R_gi, b_g, b_a, g_w)` improves `H_alone` significantly across all 3 folds and both hand-eye modes (`-0.69 mm`, 20/4 W/L on `c_masked`; `-0.57 mm`, 21/3 W/L on `orca`).

2. **ADOPTED — Arm C Boundary Accelerometer Factors (`edge_sigma_mps2 = 0.45`):**
   - Adds Arm C's two boundary second-difference accelerometer factors at `t = -1` and `t = L` (when `is_anchor[a-2]` / `is_anchor[b_end+1]`) with fixed physical scale `σ_edge = 0.45 m/s²` (`huber_acc_mps2 = 2.0`), providing C¹ velocity continuity at the gap boundaries.
   - Boundary factors are **excluded** from interior VCE `N_acc` / `SSE_acc` so interior redundancy `r_eff_acc = 3L - tr(A_red^{-1} N_acc)` remains exact.
   - **Validation evidence:** Independently improves `H_alone` by `-0.70 mm` (`c_masked`, 21/3 W/L) and `-0.64 mm` (`orca`, 22/2 W/L), and combines **additively** with `C_fixcam4_joint`:
     - `NAT-24 (c_masked)`: `14.85 → 13.46 mm` (**−1.39 mm**, 95% CI `[−1.82, −0.99]`, **23/1 W/L**, `MaxNat 26.15 → 24.52 mm`)
     - `NAT-24 (orca)`: `14.63 → 13.45 mm` (**−1.18 mm**, 95% CI `[−1.63, −0.77]`, **22/2 W/L**, `MaxNat 27.90 → 25.53 mm`)
     - `fold1_core`: `13.22 → 11.71 mm` (`c_masked`) / `12.90 → 11.66 mm` (`orca`)
     - `S-Uni` / `S-Bip` / `S-Leak` (`orca`): `25.06 → 21.70`, `27.72 → 24.03`, `17.79 → 14.93 mm` (`w_leak = 2,640`)
     - `HybCore` (`orca` / `c_masked`): `13.25 → 11.69 mm` / `12.63 → 11.38 mm`.

3. **ADOPTED — Arm C Window Span Clipping (`span_clip = True`):**
   - Clips `[ws, we) = [max(0, a-120), min(n, b+120))` against any other holdout window (`bridge.py::span`), preventing feature tracks from entering adjacent holdout intervals (affects `ep2` only; zero effect on `ep1`).

4. **REJECTED (Validation Evidence) — Arm C's `gyro_sigma`, `early_6dof`, and Fixed `w = 20000` Schedule:**
   - Tightening `gyro_sigma_deg` from `0.15°` to `0.05°` / `0.025°` catastrophically degrades `fold2_hi` (`15.88 → 17.86 / 22.35 mm`, `MaxNat → 44.8–53.5 mm`).
   - Switching Stages 1–2 to `early_6dof` (`tight` / `plain` schedules) hurts `fold3_alt`, `MaxNat`, and `S-Bip` (`27.88–28.51` vs `23.73–24.03 mm`).
   - Online Förstner VCE-MSE (`online_vce_solver.py` exact locked parameters: `gamma_vis=1.5, dg_coeff=1.0, combine_dof36="dof6", w_min=500, w_max=25000, gyro_sigma_deg=0.15, early_6dof=False`) is retained **unchanged** with zero newly tuned VCE knobs.

---

## 2. Success Criteria & Post-Hoc Policy

- **Headline number:** The single pre-registered `D-CPU` 4-arm mean (mm) from `run_real_holdout_d.py` (with `D+` as secondary).
- **Success bar:** Beat Route H-CPU (`11.87 mm`) pre-registered, keep failure window `ep1_B [1500,1650)` `< 20 mm`, and have no window regress catastrophically.
- **Transparency policy:** Any subsequent holdout ablations (`H_base+edge045`, `C_fixcam4_joint` alone, `C_joint+edge045`, `C_fixed4_joint+edge045`, `c_masked` hand-eye) are strictly post-hoc transparency diagnostics and will NEVER overwrite the pre-registered headline.
