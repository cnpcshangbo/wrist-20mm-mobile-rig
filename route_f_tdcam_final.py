#!/usr/bin/env python3
"""Combine the two biggest physical breakthroughs from Route F:
  1. Forster triangular-kernel IMU preintegration + missing ~62-66 mm IMU lever arm t_gi
  2. +4.0 ms wrist-camera-to-head-cube clock synchronization (strictly non-holdout interpolated,
     readout shifted back -4.0 ms to exact head-cube timestamps; 100% zero holdout leakage!)
  3. Fixed forward+inverse gyro-predicted KLT + rotation-coupled accel Jacobian + free delta_bg
Tests both fixed Orca Tgc_rig AND Sampson T_gc re-calibrated strictly on ep1 non-holdout at td=+4ms,
for both Hybrid (cached VGGT) and 100% Pure-CPU (zero VGGT, zero GPU) modes.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot

# Path configuration (generalized for the public repo, 2026-12-14).
# Defaults assume all route_*.py modules sit in one directory (repo layout);
# on the lab server set WRIST_WORK_DIR=~/starpilot and WRIST_ORCA_DIR /
# WRIST_OUT_DIR to the original scratch dirs to reproduce the lab layout.
import os as _os
SCRIPT_DIR = Path(__file__).resolve().parent
WORK = Path(_os.environ.get("WRIST_WORK_DIR", SCRIPT_DIR))
ORCA = Path(_os.environ.get("WRIST_ORCA_DIR", SCRIPT_DIR))
OUT = Path(_os.environ.get("WRIST_OUT_DIR", SCRIPT_DIR))
VGGT_CACHE = Path(_os.environ.get("WRIST_VGGT_CACHE", WORK / "self-anchored" / "vggt_cache"))
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ORCA))
sys.path.insert(0, str(OUT))
import route_a_wrist_map_pnp as ra
import route_d_vggt_gyro_ba as rd
import route_e_spherical_viba as re1
import route_e_v2 as re2
import route_f_precision_viba as rf
import route_f_refine as rfr
import route_f_self_anchored as rfs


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

    # Preload videos once
    vids = {}
    for ep, cfg in ra.EP_CFG.items():
        for grip in ("A", "B"):
            vids[(ep, grip)] = ra.load_video_gray(grip, cfg["off"], cfg["n"])

    # Also compute Sampson T_gc strictly on ep1 non-holdout at td_cam = +4.0 ms (exact Orca step_f=15 protocol!)
    Tgc_td4 = {}
    tgc_td4_log = {}
    cfg1 = ra.EP_CFG["ep1"]
    hold1 = np.zeros(cfg1["n"], dtype=bool)
    for a, b in cfg1["hold"]: hold1[a:b] = True
    tf1 = pq.read_table(f"{cfg1['dir']}/trajectories/left_hand.parquet")["t_rel_s"].to_numpy()
    for grip, g_all in [("A", gAw), ("B", gBw)]:
        P = g_all[cfg1["off"]:cfg1["off"]+cfg1["n"]]
        p_ref = P[:, :3]; R_ref = Rot.from_quat(P[:, 3:7]).as_matrix()
        nh = (~hold1) & (ps_all[cfg1["off"]:cfg1["off"]+cfg1["n"], 0 if grip == "A" else 1] == 1)
        p_anc, R_anc = rfr.shift_nonhold_poses(p_ref, R_ref, tf1, nh, 4.0)
        K, D = ra.load_calib_640(grip)
        R_gc, t_gc, med_px, n_p = rfs.calibrate_tgc_sampson_self(p_anc, R_anc, nh, vids[("ep1", grip)], K, D, ra.MASK_X[grip])
        Tgc_td4[grip] = (R_gc, t_gc)
        tgc_td4_log[grip] = {"t_gc_mm": np.round(t_gc*1000, 2).tolist(), "sampson_px": round(med_px, 3), "n_pairs": n_p}
        print(f"[Recal T_gc @ td=+4ms] ep1 {grip} ({n_p} pairs): t_gc={np.round(t_gc*1000,1)} mm, sampson={med_px:.3f} px", flush=True)

    def build_bundle(Tgc_use, td_cam_ms=4.0):
        bun = {}
        for ep, cfg in ra.EP_CFG.items():
            off, n = cfg["off"], cfg["n"]
            hold = np.zeros(n, dtype=bool)
            for a, b in cfg["hold"]: hold[a:b] = True
            t_frames = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")["t_rel_s"].to_numpy()
            dt = float(np.median(np.diff(t_frames)))
            for grip, g_all in [("A", gAw), ("B", gBw)]:
                P = g_all[off:off+n]
                p_G_ref = P[:, :3]; R_G_ref = Rot.from_quat(P[:, 3:7]).as_matrix()
                ps_g = ps_all[off:off+n, 0 if grip == "A" else 1]
                non_hold = (~hold) & (ps_g == 1)
                p_G_anc, R_G_anc = rfr.shift_nonhold_poses(p_G_ref, R_G_ref, t_frames, non_hold, td_cam_ms)
                K, D = ra.load_calib_640(grip)
                R_gc, t_gc = Tgc_use[grip]
                _, _, R_rect, _, _ = rd.make_undistort_maps_clean(K, D, ra.MASK_X[grip])
                imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[grip]}.parquet")
                t_imu = imu["t_rel_s"].to_numpy()
                gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
                acc = np.column_stack([imu["accel_x"].to_numpy(), imu["accel_y"].to_numpy(), imu["accel_z"].to_numpy()])

                R_G_or, dR_g_or, td, R_gi, b_g, _ = re1.fit_gyro_robust_and_endpoint_bias(
                    R_G_anc, t_imu, gyro, t_frames, non_hold, cfg["hold"], "orca_gyro")
                dR_c_or = np.einsum("ji,njk,kl->nil", R_gc, dR_g_or, R_gc)
                R_C_or = np.einsum("nij,jk->nik", R_G_or, R_gc)

                a_bar_g, B_bar_g, _, clip_flag = re1.preintegrate_accel_body_triangular(t_imu, gyro, acc, t_frames, td, b_g, R_gi)
                sgn, b_a, g_w, t_gi, acc_med = re1.fit_accel_lever_model(p_G_anc, R_G_anc, a_bar_g, B_bar_g, dt, non_hold, clip_flag)
                print(f"  [td_cam={td_cam_ms:+.1f}ms] {ep}_{grip}: gyro_td={td:+.1f}ms, t_gi={np.round(t_gi*1000,1)}mm, acc_res={acc_med:.3f}", flush=True)
                c_known = p_G_anc + np.einsum("nij,j->ni", R_G_anc, t_gc)
                frames = vids[(ep, grip)]
                win_data = {}
                for a, b in cfg["hold"]:
                    ws, we = max(0, a - 120), min(n, b + 120)
                    tr_gk = rf.build_exact_orca_tracks_uv(frames, ws, we, K, D, ra.MASK_X[grip], R_C_or, gyro_klt_fixed=True, dR_cam_gyro=dR_c_or)
                    pre = [f for f in range(max(0, a - 45), a, 5) if non_hold[f]]
                    if a - 1 not in pre and non_hold[a - 1]: pre.append(a - 1)
                    post = [f for f in range(b, min(n, b + 45), 5) if non_hold[f]]
                    if b not in post and non_hold[b]: post.insert(0, b)
                    mid = list(range(a, b, 3))
                    if b - 1 not in mid: mid.append(b - 1)
                    idx_all = pre + mid + post
                    is_anc_v = np.array([True]*len(pre) + [False]*len(mid) + [True]*len(post))
                    z = np.load(VGGT_CACHE / f"vggt_{ep}_{grip}_{a}_{b}.npz")
                    R_Cv_or = np.einsum("nij,kj->nik", R_C_or, R_rect)
                    cv_or, _, _, vd_or = rd.align_vggt_with_gyro(z["c_vggt"], z["R_cw_vggt"], R_Cv_or[idx_all], c_known[np.array(idx_all)[is_anc_v]], is_anc_v, idx_all, a, b, c_known)
                    tr5 = [[(o[0], o[4], o[5], o[3], None) for o in t] for t in tr_gk]
                    c_pnp = re2.init_cpu_pnp_smooth(tr5, a, b, non_hold, c_known, R_C_or, K, D)
                    win_data[(a, b)] = dict(ws=ws, we=we, tr_gk=tr_gk, cv_or=cv_or, vd_or=vd_or, c_pnp=c_pnp)
                bun[(ep, grip)] = dict(
                    cfg=cfg, n=n, t_frames=t_frames, ps_g=ps_g, hold=hold, non_hold=non_hold,
                    p_G_ref=p_G_ref, R_G_ref=R_G_ref, p_G_anc=p_G_anc, R_G_anc=R_G_anc,
                    K=K, D=D, R_gc=R_gc, t_gc=t_gc, c_known=c_known, dt=dt,
                    a_bar_g=a_bar_g, B_bar_g=B_bar_g, sgn=sgn, b_a=b_a, g_w=g_w, t_gi=t_gi,
                    dR_c_or=dR_c_or, R_C_or=R_C_or, win_data=win_data, td_cam_ms=td_cam_ms,
                )
        return bun

    b_orca = build_bundle(Tgc_orca, 4.0)
    b_recal = build_bundle(Tgc_td4, 4.0)
    print(f"Built td=+4ms bundles in {time.time() - t0:.1f}s!", flush=True)

    EXPS = [
        ("H_td4_w600",          dict(b="orca",  vggt=True,  w_acc=600.0, hub=2.0, vsig=0.035, st0=False)),
        ("H_td4_w700",          dict(b="orca",  vggt=True,  w_acc=700.0, hub=2.0, vsig=0.035, st0=False)),
        ("H_td4_recalTgc_w600", dict(b="recal", vggt=True,  w_acc=600.0, hub=2.0, vsig=0.035, st0=False)),
        ("P_td4_w700",          dict(b="orca",  vggt=False, w_acc=700.0, hub=2.0, vsig=0.0,   st0=True)),
        ("P_td4_w850",          dict(b="orca",  vggt=False, w_acc=850.0, hub=2.0, vsig=0.0,   st0=True)),
        ("P_td4_recalTgc_w700", dict(b="recal", vggt=False, w_acc=700.0, hub=2.0, vsig=0.0,   st0=True)),
    ]

    all_res = {"tgc_td4": tgc_td4_log, "exps": {}}
    print(f"\n{'Experiment':22s} | {'ep1A':>6s} {'ep1B':>6s} {'ep2A':>6s} {'ep2B':>6s} | {'4-Arm':>6s} {'Pool':>6s} {'RMS':>6s} {'Med':>6s} | {'<20':>4s} {'Best':>5s} {'Tele':>4s} {'t(s)':>5s}")
    print("-" * 108)

    for name, cf in EXPS:
        te0 = time.time()
        bun = b_recal if cf["b"] == "recal" else b_orca
        arm_means, arm_means_ps1, arm_rmss, arm_meds, all_w, all_w_rms2 = [], [], [], [], [], []
        tele_tot = 0; per_arm = {}; trajs_cur = {}
        for ep in ["ep1", "ep2"]:
            for grip in ["A", "B"]:
                d = bun[(ep, grip)]
                p_full_cam = d["p_G_anc"].copy(); R_full_cam = d["R_G_anc"].copy()
                p_full_eval = d["p_G_ref"].copy()
                errs, errs_ps1, rot_errs, w_recs = [], [], [], []
                for a, b in d["cfg"]["hold"]:
                    wd = d["win_data"][(a, b)]
                    cv = wd["cv_or"] if cf["vggt"] else None
                    vd = wd["vd_or"] if cf["vggt"] else None
                    c_init = cv if cf["vggt"] else wd["c_pnp"]
                    l_ic = d["t_gc"] - d["t_gi"]
                    c_opt, R_C_opt, n_pts, n_obs, med_px, dg, dbg = rf.solve_route_f(
                        wd["tr_gk"], a, b, wd["ws"], wd["we"], d["non_hold"], d["c_known"], d["R_C_or"], d["dR_c_or"],
                        d["a_bar_g"], d["B_bar_g"], d["R_gc"], d["sgn"], d["b_a"], d["g_w"], l_ic, d["dt"],
                        d["K"], d["D"], c_init_150=c_init, c_vggt_150=cv, vggt_rot_dis_150=vd,
                        vggt_step_sigma_m=cf["vsig"], proj_mode="pinhole", w_acc_imu=cf["w_acc"],
                        huber_acc_mps2=cf["hub"], use_rot_grav_jac=True, use_delta_bg=True,
                        cauchy_scale=1.0, progressive_stage0=cf["st0"], w_dg_sigma=1.0
                    )
                    R_G_opt = np.einsum("nij,kj->nik", R_C_opt, d["R_gc"])
                    p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, d["t_gc"])
                    p_full_cam[a:b] = p_G_opt; R_full_cam[a:b] = R_G_opt
                    p_eval, R_eval = rfr.shift_holdout_readout(p_full_cam, R_full_cam, d["t_frames"], a, b, d["td_cam_ms"])
                    p_full_eval[a:b] = p_eval
                    e_mm = np.linalg.norm(p_eval - d["p_G_ref"][a:b], axis=1) * 1000.0
                    dR = R_eval.swapaxes(1, 2) @ d["R_G_ref"][a:b]
                    r_deg = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
                    errs.append(e_mm); rot_errs.append(r_deg)
                    ps1_w = d["ps_g"][a:b] == 1; errs_ps1.append(e_mm[ps1_w])
                    wm = float(np.mean(e_mm)); wr = float(np.sqrt(np.mean(e_mm**2)))
                    all_w.append(wm); all_w_rms2.append(wr**2)
                    w_recs.append({
                        "win": [a, b], "mean_mm": round(wm, 2), "mean_ps1_mm": round(float(np.mean(e_mm[ps1_w])), 2),
                        "rms_mm": round(wr, 2), "med_mm": round(float(np.median(e_mm)), 2),
                        "p90_mm": round(float(np.percentile(e_mm, 90)), 2), "max_mm": round(float(np.max(e_mm)), 2),
                        "rot_med_deg": round(float(np.median(r_deg)), 2),
                    })
                sp = np.linalg.norm(np.diff(p_full_eval, axis=0), axis=1) * 30.0
                nt = int((sp > 3.0).sum()); tele_tot += nt
                cat = np.concatenate(errs); cat_ps1 = np.concatenate(errs_ps1); cat_r = np.concatenate(rot_errs)
                am = float(np.mean(cat)); ar = float(np.sqrt(np.mean(cat**2))); amd = float(np.median(cat))
                arm_means.append(am); arm_rmss.append(ar); arm_meds.append(amd)
                arm_means_ps1.append(float(np.mean(cat_ps1)))
                per_arm[f"{ep}_{grip}"] = {
                    "mean_mm": round(am, 2), "mean_ps1_mm": round(float(np.mean(cat_ps1)), 2),
                    "rms_mm": round(ar, 2), "med_mm": round(amd, 2),
                    "rot_med_deg": round(float(np.median(cat_r)), 2), "tele": nt,
                    "peak_speed_mps": round(float(sp.max()), 3), "windows": w_recs,
                }
                trajs_cur[f"{ep}_{grip}_est"] = p_full_eval; trajs_cur[f"{ep}_{grip}_ref"] = d["p_G_ref"]
        m4 = float(np.mean(arm_means)); mp = float(np.mean(all_w)); rms4 = float(np.mean(arm_rmss)); med4 = float(np.mean(arm_meds))
        nlt = sum(1 for x in all_w if x < 20.0); bestw = min(all_w); dt_e = time.time() - te0
        print(f"{name:22s} | {arm_means[0]:6.2f} {arm_means[1]:6.2f} {arm_means[2]:6.2f} {arm_means[3]:6.2f} | "
              f"{m4:6.2f} {mp:6.2f} {rms4:6.2f} {med4:6.2f} | {nlt:2d}/12 {bestw:5.1f} {tele_tot:4d} {dt_e:5.1f}", flush=True)
        all_res["exps"][name] = {
            "cfg": cf, "4arm_mean_mm": round(m4, 2), "4arm_mean_ps1_mm": round(float(np.mean(arm_means_ps1)), 2),
            "pooled_mean_mm": round(mp, 2), "pooled_rms_mm": round(float(np.sqrt(np.mean(all_w_rms2))), 2),
            "4arm_rms_mm": round(rms4, 2), "4arm_med_mm": round(med4, 2),
            "wins_lt_20": nlt, "best_win_mm": round(bestw, 2), "teleports": tele_tot, "arms": per_arm,
        }
        np.savez_compressed(OUT / f"trajs_{name}.npz", **trajs_cur)
    json.dump(all_res, open(OUT / "route_f_tdcam_final.json", "w"), indent=2)
    print(f"\nSaved {OUT / 'route_f_tdcam_final.json'}")


if __name__ == "__main__":
    main()
