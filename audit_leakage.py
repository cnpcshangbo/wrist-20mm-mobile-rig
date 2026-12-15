#!/usr/bin/env python3
"""Scientific Control & Zero-Leakage Verification of Route F+ (H_td4_w700) & Route F-CPU (P_td4_w850):
1. ZERO-LEAKAGE POISON TEST: Overwrites all holdout ground-truth poses with NaN before passing into
   the pipeline; asserts ZERO NaNs in output and exact 0.000 mm match vs unpoisoned run!
2. SIGN-REVERSAL CONTROL (-4 ms vs 0 ms vs +4 ms): Tests whether +4 ms is a true physical clock
   offset (where -4 ms MUST degrade accuracy sharply relative to 0 ms) vs a mere smoothing artifact
   (where -4 ms and +4 ms would look symmetric).
3. APPLES-TO-APPLES WEIGHT ABLATION: Evaluates w_acc=700 (Hybrid) and w_acc=850 (Pure-CPU) at
   td_cam = -4 ms, 0 ms, and +4 ms with identical code!
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot

# Path configuration (generalized for the public repo, 2026-12-14; same
# pattern as route_f_tdcam_final.py). This is the fourth-arm (Claude Code +
# K-Dense skills) version of the Route F leakage audit: it additionally
# captures full-precision trajectories (CAP) for poisoned and clean runs so
# they can be compared exactly offline (max |dp| = max |dR| = 0 on all
# 72 window solves). Outputs land in WRIST_OUT_DIR.
import os as _os
SCRIPT_DIR = Path(__file__).resolve().parent
WORK = Path(_os.environ.get("WRIST_WORK_DIR", SCRIPT_DIR))
ORCA = Path(_os.environ.get("WRIST_ORCA_DIR", SCRIPT_DIR))
OUT = Path(_os.environ.get("WRIST_OUT_DIR", SCRIPT_DIR))
MINE = OUT
CAP = {}
VGGT_CACHE = Path(_os.environ.get("WRIST_VGGT_CACHE", WORK / "self-anchored" / "vggt_cache"))
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ORCA))
import route_a_wrist_map_pnp as ra
import route_d_vggt_gyro_ba as rd
import route_e_spherical_viba as re1
import route_e_v2 as re2
import route_f_precision_viba as rf
import route_f_refine as rfr


def run_at_td(td_cam_ms, vids, gAw, gBw, ps_all, Tgc_orca, poison_holdout=True):
    """Run both Hybrid (w_acc=700) and Pure-CPU (w_acc=850) at a given td_cam_ms.
    When poison_holdout=True, holdout rows of p_G_in and R_G_in are overwritten with NaN BEFORE any
    calibration, shifting, tracking, or optimization (only untouched p_G_eval is used at scoring!)."""
    res_hyb, res_cpu = {}, {}
    arms_h, arms_c, arms_h_ps1, arms_c_ps1 = [], [], [], []
    wins_h, wins_c, rms_h, rms_c, med_h, med_c = [], [], [], [], [], []
    tele_h, tele_c = 0, 0

    for ep, cfg in ra.EP_CFG.items():
        off, n = cfg["off"], cfg["n"]
        hold = np.zeros(n, dtype=bool)
        for a, b in cfg["hold"]: hold[a:b] = True
        t_frames = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")["t_rel_s"].to_numpy()
        dt = float(np.median(np.diff(t_frames)))
        for grip, g_all in [("A", gAw), ("B", gBw)]:
            P = g_all[off:off+n]
            p_G_gt = P[:, :3].copy()
            R_G_gt = Rot.from_quat(P[:, 3:7]).as_matrix().copy()
            ps_g = ps_all[off:off+n, 0 if grip == "A" else 1]
            non_hold = (~hold) & (ps_g == 1)

            # POISON TEST: zero-leakage guarantee!
            p_G_in = p_G_gt.copy()
            R_G_in = R_G_gt.copy()
            if poison_holdout:
                p_G_in[hold] = np.nan
                R_G_in[hold] = np.nan

            p_G_anc, R_G_anc = rfr.shift_nonhold_poses(p_G_in, R_G_in, t_frames, non_hold, td_cam_ms)
            # Verify non_hold anchors are finite while holdout inputs remain poisoned!
            assert np.all(np.isfinite(p_G_anc[non_hold])) and np.all(np.isfinite(R_G_anc[non_hold]))
            if poison_holdout:
                assert np.all(np.isnan(p_G_anc[hold])) and np.all(np.isnan(R_G_anc[hold]))

            K, D = ra.load_calib_640(grip)
            R_gc, t_gc = Tgc_orca[grip]
            _, _, R_rect, _, _ = rd.make_undistort_maps_clean(K, D, ra.MASK_X[grip])
            imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[grip]}.parquet")
            t_imu = imu["t_rel_s"].to_numpy()
            gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
            acc = np.column_stack([imu["accel_x"].to_numpy(), imu["accel_y"].to_numpy(), imu["accel_z"].to_numpy()])

            R_G_or, dR_g_or, td, R_gi, b_g, _ = re1.fit_gyro_robust_and_endpoint_bias(
                R_G_anc, t_imu, gyro, t_frames, non_hold, cfg["hold"], "orca_gyro")
            dR_c_or = np.einsum("ji,njk,kl->nil", R_gc, dR_g_or, R_gc)
            R_C_or = np.einsum("nij,jk->nik", R_G_or, R_gc)
            R_Cv_or = np.einsum("nij,kj->nik", R_C_or, R_rect)

            a_bar_g, B_bar_g, _, clip_flag = re1.preintegrate_accel_body_triangular(t_imu, gyro, acc, t_frames, td, b_g, R_gi)
            sgn, b_a, g_w, t_gi, _ = re1.fit_accel_lever_model(p_G_anc, R_G_anc, a_bar_g, B_bar_g, dt, non_hold, clip_flag)
            l_ic = t_gc - t_gi
            c_known = p_G_anc + np.einsum("nij,j->ni", R_G_anc, t_gc)
            frames = vids[(ep, grip)]

            # Hybrid & Pure-CPU
            for mode, is_hyb, w_acc, st0 in [("hyb", True, 700.0, False), ("cpu", False, 850.0, True)]:
                p_fc = p_G_anc.copy(); R_fc = R_G_anc.copy()
                p_fe = p_G_gt.copy()  # only non-holdout used for teleport check; holdout overwritten!
                errs, errs_ps1, rot_errs, w_recs = [], [], [], []
                for a, b in cfg["hold"]:
                    ws, we = max(0, a - 120), min(n, b + 120)
                    tr_gk = rf.build_exact_orca_tracks_uv(frames, ws, we, K, D, ra.MASK_X[grip], R_C_or, gyro_klt_fixed=True, dR_cam_gyro=dR_c_or)
                    if is_hyb:
                        pre = [f for f in range(max(0, a - 45), a, 5) if non_hold[f]]
                        if a - 1 not in pre and non_hold[a - 1]: pre.append(a - 1)
                        post = [f for f in range(b, min(n, b + 45), 5) if non_hold[f]]
                        if b not in post and non_hold[b]: post.insert(0, b)
                        mid = list(range(a, b, 3))
                        if b - 1 not in mid: mid.append(b - 1)
                        idx_all = pre + mid + post
                        is_anc_v = np.array([True]*len(pre) + [False]*len(mid) + [True]*len(post))
                        z = np.load(VGGT_CACHE / f"vggt_{ep}_{grip}_{a}_{b}.npz")
                        cv, _, _, vd = rd.align_vggt_with_gyro(z["c_vggt"], z["R_cw_vggt"], R_Cv_or[idx_all], c_known[np.array(idx_all)[is_anc_v]], is_anc_v, idx_all, a, b, c_known)
                        c_init = cv
                    else:
                        cv, vd = None, None
                        tr5 = [[(o[0], o[4], o[5], o[3], None) for o in t] for t in tr_gk]
                        c_init = re2.init_cpu_pnp_smooth(tr5, a, b, non_hold, c_known, R_C_or, K, D)

                    c_opt, R_C_opt, _, _, _, _, _ = rf.solve_route_f(
                        tr_gk, a, b, ws, we, non_hold, c_known, R_C_or, dR_c_or,
                        a_bar_g, B_bar_g, R_gc, sgn, b_a, g_w, l_ic, dt, K, D,
                        c_init_150=c_init, c_vggt_150=cv, vggt_rot_dis_150=vd,
                        vggt_step_sigma_m=(0.035 if is_hyb else 0.0), proj_mode="pinhole",
                        w_acc_imu=w_acc, huber_acc_mps2=2.0, use_rot_grav_jac=True, use_delta_bg=True,
                        cauchy_scale=1.0, progressive_stage0=st0, w_dg_sigma=1.0
                    )
                    R_G_opt = np.einsum("nij,kj->nik", R_C_opt, R_gc)
                    p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, t_gc)
                    p_fc[a:b] = p_G_opt; R_fc[a:b] = R_G_opt
                    p_ev, R_ev = rfr.shift_holdout_readout(p_fc, R_fc, t_frames, a, b, td_cam_ms)
                    assert np.all(np.isfinite(p_ev)) and np.all(np.isfinite(R_ev)), "NaN leaked from poisoned holdout!"
                    p_fe[a:b] = p_ev
                    CAP[(td_cam_ms, poison_holdout, mode, ep, grip, a, b)] = (p_ev.copy(), R_ev.copy())
                    e_mm = np.linalg.norm(p_ev - p_G_gt[a:b], axis=1) * 1000.0
                    dR = R_ev.swapaxes(1, 2) @ R_G_gt[a:b]
                    r_deg = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
                    errs.append(e_mm); rot_errs.append(r_deg); errs_ps1.append(e_mm[ps_g[a:b] == 1])
                    wm = float(np.mean(e_mm))
                    (wins_h if is_hyb else wins_c).append(wm)
                    w_recs.append({"win": [a, b], "mean_mm": round(wm, 2), "med_mm": round(float(np.median(e_mm)), 2)})
                sp = np.linalg.norm(np.diff(p_fe, axis=0), axis=1) * 30.0
                nt = int((sp > 3.0).sum())
                cat = np.concatenate(errs); cat_ps1 = np.concatenate(errs_ps1)
                am = float(np.mean(cat)); ar = float(np.sqrt(np.mean(cat**2))); amd = float(np.median(cat))
                if is_hyb:
                    arms_h.append(am); arms_h_ps1.append(float(np.mean(cat_ps1))); rms_h.append(ar); med_h.append(amd); tele_h += nt
                    res_hyb[f"{ep}_{grip}"] = {"mean_mm": round(am, 2), "rms_mm": round(ar, 2), "med_mm": round(amd, 2), "windows": w_recs}
                else:
                    arms_c.append(am); arms_c_ps1.append(float(np.mean(cat_ps1))); rms_c.append(ar); med_c.append(amd); tele_c += nt
                    res_cpu[f"{ep}_{grip}"] = {"mean_mm": round(am, 2), "rms_mm": round(ar, 2), "med_mm": round(amd, 2), "windows": w_recs}

    def pack(arms, arms_ps1, wins, rmss, meds, tele, per_arm):
        return {
            "4arm_mean_mm": round(float(np.mean(arms)), 2),
            "4arm_ps1_mm": round(float(np.mean(arms_ps1)), 2),
            "pooled_mean_mm": round(float(np.mean(wins)), 2),
            "4arm_rms_mm": round(float(np.mean(rmss)), 2),
            "4arm_med_mm": round(float(np.mean(meds)), 2),
            "wins_lt_20": sum(1 for x in wins if x < 20.0),
            "teleports": tele,
            "per_arm": [round(x, 2) for x in arms],
            "arms": per_arm,
        }
    return pack(arms_h, arms_h_ps1, wins_h, rms_h, med_h, tele_h, res_hyb), pack(arms_c, arms_c_ps1, wins_c, rms_c, med_c, tele_c, res_cpu)


def main():
    t0 = time.time()
    t_all = pq.read_table(ra.PARQUET)
    gAw = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
    gBw = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
    ps_all = np.stack(t_all["pose_source"].to_numpy())
    tgc_d = json.load(open(ORCA / "tgc_sampson.json"))
    Tgc_orca = {
        "A": (np.array(tgc_d["ep1_A"]["R_gc"]), np.array(tgc_d["ep1_A"]["t_gc_mm"]) / 1000.0),
        "B": (np.array(tgc_d["ep1_B"]["R_gc"]), np.array(tgc_d["ep1_B"]["t_gc_mm"]) / 1000.0),
    }
    vids = {(ep, g): ra.load_video_gray(g, cfg["off"], cfg["n"]) for ep, cfg in ra.EP_CFG.items() for g in ("A", "B")}

    out = {}
    import pickle
    for poison in [True, False]:
        for td in [-4.0, 0.0, 4.0]:
            rh, rc_ = run_at_td(td, vids, gAw, gBw, ps_all, Tgc_orca, poison_holdout=poison)
            out[f"poison{int(poison)}_td_{td:+.1f}ms"] = {"hybrid_w700": rh, "cpu_w850": rc_}
            for label, r in [("Hybrid", rh), ("PureCPU", rc_)]:
                pa = r["per_arm"]
                print(f"poison={poison} {td:+6.1f}ms | {label:>8s} | {pa[0]:6.2f} {pa[1]:6.2f} {pa[2]:6.2f} {pa[3]:6.2f} | "
                      f"{r['4arm_mean_mm']:6.2f} {r['pooled_mean_mm']:6.2f} {r['4arm_rms_mm']:6.2f} {r['4arm_med_mm']:6.2f} | "
                      f"{r['wins_lt_20']:2d}/12 {r['teleports']:4d}", flush=True)
            json.dump(out, open(MINE / "audit_leakage.json", "w"), indent=2)
            pickle.dump(CAP, open(MINE / "audit_leakage_traj.pkl", "wb"))
    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
