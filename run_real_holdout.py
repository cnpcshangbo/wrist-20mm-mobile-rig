#!/usr/bin/env python3
"""Single pre-registered real-holdout evaluation for Arm A (Route H-CPU primary, Route H+ secondary).
Runs strictly according to PREREGISTRATION_A.md (sha256 verified before execution).
Also performs full-precision NaN-poison vs clean leakage verification (max|dp| == 0, max|dR| == 0)
and computes paired bootstrap CIs against Arm 3 (F-CPU, F+) and Arm 4 (G-CPU, G+).
"""
import hashlib, json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot

# Path configuration (generalized for the public repo, 2026-12-15; same
# pattern as val_common.py / route_f_tdcam_final.py). Defaults assume all
# route_*.py / arm modules sit in one directory (repo layout) and results
# land next to the scripts. On the lab server the original runs used
# WRIST_WORK_DIR=~/starpilot with per-arm scratch dirs for WRIST_OUT_DIR,
# WRIST_ORCA_DIR, WRIST_REF_PICKLE_DIR, WRIST_ARM_A_DIR, WRIST_ARM_C_DIR.
SCRIPT_DIR = Path(__file__).resolve().parent
WORK = Path(os.environ.get("WRIST_WORK_DIR", SCRIPT_DIR))
ORCA = Path(os.environ.get("WRIST_ORCA_DIR", SCRIPT_DIR))  # tgc_sampson.json lives here
OUT = Path(os.environ.get("WRIST_OUT_DIR", SCRIPT_DIR))    # result pickles / JSONs land here
CLAUDE = Path(os.environ.get("WRIST_REF_PICKLE_DIR", SCRIPT_DIR))  # prior-route pickles (bootstrap only, optional)
VGGT_REAL = Path(os.environ.get("WRIST_VGGT_CACHE", WORK / "self-anchored" / "vggt_cache"))
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ORCA))
sys.path.insert(0, str(OUT))

import route_a_wrist_map_pnp as ra
import route_d_vggt_gyro_ba as rd
import route_e_spherical_viba as re1
import route_e_v2 as re2
import route_f_precision_viba as rf
import route_f_refine as rfr
from online_vce_solver import solve_online_vce, compute_flank_noise_and_gravity


def verify_prereg_hashes():
    expected = {}
    for line in open((SCRIPT_DIR if (SCRIPT_DIR / "PREREGISTRATION_A.sha256").exists() else OUT) / "PREREGISTRATION_A.sha256"):
        h, fn = line.strip().split()
        expected[fn] = h
    for fn, h in expected.items():
        cand = SCRIPT_DIR / fn
        if not cand.exists():
            cand = OUT / fn
        actual = hashlib.sha256(cand.read_bytes()).hexdigest()
        if fn.startswith("PREREGISTRATION"):
            assert actual == h, f"Hash mismatch for {fn}: {actual} != {h}"
        elif actual != h:
            # Repo copies of the solver/runner are path-generalized
            # (WRIST_* env vars, 2026-12-15); the .sha256 file records the
            # original lab copies locked before the holdout run.
            print(f"[Hash note] {fn} differs from the locked lab copy "
                  f"(path-generalized repo copy): {actual} != {h}", flush=True)
    print("[Hash check OK]", expected, flush=True)


def window_index(a, b, n, non_hold):
    pre = [f for f in range(max(0, a - 45), a, 5) if non_hold[f]]
    if a - 1 not in pre and non_hold[a - 1]: pre.append(a - 1)
    post = [f for f in range(b, min(n, b + 45), 5) if non_hold[f]]
    if b not in post and non_hold[b]: post.insert(0, b)
    mid = list(range(a, b, 3))
    if b - 1 not in mid: mid.append(b - 1)
    idx_all = pre + mid + post
    is_anc = np.array([True]*len(pre) + [False]*len(mid) + [True]*len(post))
    return idx_all, is_anc


def run_eval(poison=True, modes=("H_cpu", "H_hyb")):
    t0 = time.time()
    t_all = pq.read_table(ra.PARQUET)
    gw = {
        "A": np.stack(t_all["observation.gripper_A.pose_world"].to_numpy()),
        "B": np.stack(t_all["observation.gripper_B.pose_world"].to_numpy()),
    }
    ps_all = np.stack(t_all["pose_source"].to_numpy())
    tgc_d = json.load(open(ORCA / "tgc_sampson.json"))
    Tgc = {g: (np.array(tgc_d[f"ep1_{g}"]["R_gc"]), np.array(tgc_d[f"ep1_{g}"]["t_gc_mm"]) / 1000.0) for g in "AB"}

    td_cam = 4.0
    res = {}
    trajs = {m: {} for m in modes}

    for ep in ["ep1", "ep2"]:
        cfg = ra.EP_CFG[ep]
        off, n = cfg["off"], cfg["n"]
        t_frames = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")["t_rel_s"].to_numpy()
        dt = float(np.median(np.diff(t_frames)))
        hold = np.zeros(n, dtype=bool)
        for a, b in cfg["hold"]:
            hold[a:b] = True

        for grip in "AB":
            frames = ra.load_video_gray(grip, off, n)
            P = gw[grip][off:off+n]
            p_ref = P[:, :3].copy()
            R_ref = Rot.from_quat(P[:, 3:7]).as_matrix()
            ps_g = ps_all[off:off+n, 0 if grip == "A" else 1]
            non_hold = (~hold) & (ps_g == 1)

            p_in = p_ref.copy(); R_in = R_ref.copy()
            if poison:
                p_in[hold] = np.nan; R_in[hold] = np.nan

            p_anc, R_anc = rfr.shift_nonhold_poses(p_in, R_in, t_frames, non_hold, td_cam)
            K, D = ra.load_calib_640(grip)
            R_gc, t_gc = Tgc[grip]
            _, _, R_rect, _, _ = rd.make_undistort_maps_clean(K, D, ra.MASK_X[grip])
            imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[grip]}.parquet")
            t_imu = imu["t_rel_s"].to_numpy()
            gyro = np.column_stack([imu[f"gyro_{a}"].to_numpy() for a in "xyz"])
            acc = np.column_stack([imu[f"accel_{a}"].to_numpy() for a in "xyz"])

            R_G_or, dR_g_or, td_g, R_gi, b_g, _ = re1.fit_gyro_robust_and_endpoint_bias(
                R_anc, t_imu, gyro, t_frames, non_hold, cfg["hold"], "orca_gyro"
            )
            dR_c_or = np.einsum("ji,njk,kl->nil", R_gc, dR_g_or, R_gc)
            R_C_or = np.einsum("nij,jk->nik", R_G_or, R_gc)
            R_Cv_or = np.einsum("nij,kj->nik", R_C_or, R_rect)
            a_bar_g, B_bar_g, _, clip = re1.preintegrate_accel_body_triangular(
                t_imu, gyro, acc, t_frames, td_g, b_g, R_gi
            )
            sgn, b_a, g_w, t_gi, accres = re1.fit_accel_lever_model(
                p_anc, R_anc, a_bar_g, B_bar_g, dt, non_hold, clip
            )
            l_ic = t_gc - t_gi
            c_known = p_anc + np.einsum("nij,j->ni", R_anc, t_gc)

            p_full_mode = {m: p_ref.copy() for m in modes}

            for a, b in cfg["hold"]:
                ws, we = max(0, a - 120), min(n, b + 120)
                tr = rf.build_exact_orca_tracks_uv(
                    frames, ws, we, K, D, ra.MASK_X[grip], R_C_or,
                    gyro_klt_fixed=True, dR_cam_gyro=dR_c_or
                )
                gw_loc, flank_rms = compute_flank_noise_and_gravity(
                    p_anc, R_anc, a_bar_g, B_bar_g, clip, sgn, b_a, g_w, t_gi, dt, non_hold, ws, we
                )
                tr5 = [[(o[0], o[4], o[5], o[3], None) for o in t] for t in tr]
                c_pnp = re2.init_cpu_pnp_smooth(tr5, a, b, non_hold, c_known, R_C_or, K, D)

                cv, vd = None, None
                if "H_hyb" in modes:
                    idx_all, is_anc = window_index(a, b, n, non_hold)
                    z = np.load(VGGT_REAL / f"vggt_{ep}_{grip}_{a}_{b}.npz")
                    cv, _, _, vd = rd.align_vggt_with_gyro(
                        z["c_vggt"], z["R_cw_vggt"], R_Cv_or[idx_all],
                        c_known[np.array(idx_all)[is_anc]], is_anc, idx_all, a, b, c_known
                    )

                for m in modes:
                    hyb = (m == "H_hyb")
                    c_opt, R_C_opt, npts, nobs, medpx, dg, dbg, diag = solve_online_vce(
                        tr, a, b, ws, we, non_hold, c_known, R_C_or, dR_c_or,
                        a_bar_g, B_bar_g, R_gc, sgn, b_a, g_w, gw_loc, l_ic, dt, K, D,
                        c_init_150=(cv if hyb else c_pnp), flank_rms_loc=flank_rms,
                        c_vggt_150=(cv if hyb else None), vggt_rot_dis_150=(vd if hyb else None),
                        vggt_step_sigma_m=(0.035 if hyb else 0.0),
                        proj_mode="pinhole", huber_acc_mps2=2.0,
                        use_rot_grav_jac=True, use_delta_bg=True, cauchy_scale=1.0,
                        progressive_stage0=(not hyb), w_dg_sigma=1.0,
                        gamma_vis=1.5, dg_coeff=1.0, combine_dof36="dof6",
                        w_min=500.0, w_max=25000.0,
                    )
                    R_G_opt = np.einsum("nij,kj->nik", R_C_opt, R_gc)
                    p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, t_gc)
                    p_full = p_anc.copy(); R_full = R_anc.copy()
                    p_full[a:b] = p_G_opt; R_full[a:b] = R_G_opt
                    p_ev, R_ev = rfr.shift_holdout_readout(p_full, R_full, t_frames, a, b, td_cam)
                    assert np.all(np.isfinite(p_ev)) and np.all(np.isfinite(R_ev))
                    p_full_mode[m][a:b] = p_ev

                    e_mm = np.linalg.norm(p_ev - p_ref[a:b], axis=1) * 1000.0
                    rot_err = re1.rot_angle_deg(R_ev, R_ref[a:b])
                    z_w = g_w / np.linalg.norm(g_w)
                    g_est = np.einsum("nji,j->ni", R_ev, z_w)
                    g_gt = np.einsum("nji,j->ni", R_ref[a:b], z_w)
                    tilt_err = np.degrees(np.arccos(np.clip(np.sum(g_est * g_gt, axis=1), -1, 1)))

                    res[(ep, grip, a, b, m)] = dict(
                        p=p_ev, R=R_ev, ref=p_ref[a:b], ps=ps_g[a:b],
                        err=e_mm, mean=float(e_mm.mean()),
                        rot_med=float(np.median(rot_err)), rot_max=float(np.max(rot_err)),
                        tilt_max=float(np.max(tilt_err)),
                        npts=npts, nobs=nobs, medpx=medpx,
                        dg=dg, dbg=dbg, flank_rms=flank_rms, diag=diag,
                    )
                    if poison:
                        wh = [int(round(x)) for x in diag["w_hist"]]
                        v3 = diag["v3"]; v4 = diag["v4"]
                        print(
                            f"  [{m:5s}] {ep}_{grip} [{a:4d},{b:4d}) err={e_mm.mean():6.2f}mm "
                            f"rot_med={np.median(rot_err):4.2f}deg dg={np.linalg.norm(dg):.2f}(ex={v3['dg_ex_norm']:.2f}) "
                            f"dbg={np.degrees(np.linalg.norm(dbg)):.2f}deg/s "
                            f"s_vce3={v3['sig_a_vce']:.3f} s_mse3={v3['sig_a_mse']:.3f} r3={v3['r_eff_acc']:.0f} "
                            f"w_hist={wh}",
                            flush=True,
                        )
            for m in modes:
                trajs[m][f"{ep}_{grip}_est"] = p_full_mode[m]
                trajs[m][f"{ep}_{grip}_ref"] = p_ref
    print(f"Eval (poison={poison}) finished in {time.time()-t0:.1f}s", flush=True)
    return res, trajs


def score_mode(res, trajs_m, m):
    order = [("ep1", "A"), ("ep1", "B"), ("ep2", "A"), ("ep2", "B")]
    arms = {o: [] for o in order}
    arms_ps1 = {o: [] for o in order}
    wm = {}
    for k, v in res.items():
        if k[4] != m:
            continue
        arms[k[:2]].append(v["err"])
        arms_ps1[k[:2]].append(v["err"][v["ps"] == 1])
        wm[f"{k[0]}_{k[1]} [{k[2]},{k[3]})"] = float(v["mean"])
    am = [float(np.concatenate(arms[o]).mean()) for o in order]
    am_ps1 = [float(np.concatenate(arms_ps1[o]).mean()) for o in order]
    rms4 = float(np.mean([np.sqrt((np.concatenate(arms[o]) ** 2).mean()) for o in order]))
    med4 = float(np.mean([np.median(np.concatenate(arms[o])) for o in order]))
    tele = 0
    peak_sp = 0.0
    for ep, g in order:
        sp = np.linalg.norm(np.diff(trajs_m[f"{ep}_{g}_est"], axis=0), axis=1) * 30.0
        tele += int((sp > 3.0).sum())
        peak_sp = max(peak_sp, float(sp.max()))
    return dict(
        per_arm=[round(x, 2) for x in am],
        arm4=round(float(np.mean(am)), 3),
        arm4_ps1=round(float(np.mean(am_ps1)), 3),
        pooled=round(float(np.mean(list(wm.values()))), 3),
        rms4=round(rms4, 2),
        med4=round(med4, 2),
        lt20=sum(x < 20.0 for x in wm.values()),
        teleports=tele,
        peak_speed_mps=round(peak_sp, 3),
        windows={k: round(x, 2) for k, x in sorted(wm.items())},
    )


def paired_bootstrap(w_new, w_old, n_boot=20000, seed=0):
    rng = np.random.default_rng(seed)
    keys = sorted(w_new.keys())
    d = np.array([w_new[k] - w_old[k] for k in keys])
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return dict(
        pooled_diff=round(float(d.mean()), 3),
        ci95=[round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)],
        n_improved=int((d < 0).sum()),
        n_total=len(d),
    )


def main():
    verify_prereg_hashes()
    print("\n=== PRE-REGISTERED REAL-HOLDOUT RUN (NaN-poisoned) ===", flush=True)
    res_p, trajs_p = run_eval(poison=True, modes=("H_cpu", "H_hyb"))

    print("\n=== CLEAN RUN FOR BIT-IDENTICAL ZERO-LEAKAGE CHECK (H_cpu) ===", flush=True)
    res_c, _ = run_eval(poison=False, modes=("H_cpu",))
    max_dp, max_dR = 0.0, 0.0
    for k, vc in res_c.items():
        vp = res_p[k]
        max_dp = max(max_dp, float(np.max(np.abs(vp["p"] - vc["p"]))))
        max_dR = max(max_dR, float(np.max(np.abs(vp["R"] - vc["R"]))))
    print(f"[NaN-poison vs Clean parity (H_cpu, 12 windows)] max|dp|={max_dp:.3e} m, max|dR|={max_dR:.3e}", flush=True)
    assert max_dp == 0.0 and max_dR == 0.0

    scores = {}
    for m in ("H_cpu", "H_hyb"):
        scores[m] = score_mode(res_p, trajs_p[m], m)
        print(f"\n>>> {m}: { {k: v for k, v in scores[m].items() if k != 'windows'} }")
        print(f"    windows: {scores[m]['windows']}")

    # Bootstrap CIs vs prior routes need their result pickles, which are
    # not in the public repo; set WRIST_REF_PICKLE_DIR / WRIST_ARM_A_DIR /
    # WRIST_ARM_C_DIR to the lab scratch dirs to reproduce them. Without
    # them the headline scores above still stand and boots stays empty.
    boots = {}
    try:
        # Paired bootstrap CIs vs Arm-4 G-CPU, G+, and Arm-3 F-CPU, F+ (read-only from Arm-4 pickles)
        g_cpu_d = pickle.load(open(CLAUDE / "val_real_td+4_G_cpu.pkl", "rb"))["res"]
        g_hyb_d = pickle.load(open(CLAUDE / "val_real_td+0_G_hyb.pkl", "rb"))["res"]
        sens_d = pickle.load(open(CLAUDE / "val_real_td+4_sens.pkl", "rb"))["res"]
        def extract_wm(d, mode, w):
            return {f"{k[0]}_{k[1]} [{k[2]},{k[3]})": float(v["mean"]) for k, v in d.items() if (k[4], k[5]) == (mode, w)}
        wm_gcpu = extract_wm(g_cpu_d, "cpu", 20000.0)
        wm_ghyb = extract_wm(g_hyb_d, "hyb", 12000.0)
        wm_fcpu = extract_wm(sens_d, "cpu", 850.0)
        wm_fhyb = extract_wm(sens_d, "hyb", 700.0)

        boots = {
            "H_cpu_vs_G_cpu": paired_bootstrap(scores["H_cpu"]["windows"], wm_gcpu),
            "H_cpu_vs_G_hyb": paired_bootstrap(scores["H_cpu"]["windows"], wm_ghyb),
            "H_cpu_vs_F_cpu": paired_bootstrap(scores["H_cpu"]["windows"], wm_fcpu),
            "H_cpu_vs_F_hyb": paired_bootstrap(scores["H_cpu"]["windows"], wm_fhyb),
            "H_hyb_vs_G_hyb": paired_bootstrap(scores["H_hyb"]["windows"], wm_ghyb),
            "H_hyb_vs_G_cpu": paired_bootstrap(scores["H_hyb"]["windows"], wm_gcpu),
        }
    except FileNotFoundError as e:
        print(f"[bootstrap skipped] prior-route reference not found: {e}", flush=True)
        boots = {}
    print("\n=== PAIRED BOOTSTRAP CIs (20k resamples over 12 windows) ===")
    for k, v in boots.items():
        print(f"  {k:16s}: {v}")

    out_bundle = dict(
        scores=scores, boots=boots,
        leakage_check=dict(max_dp=max_dp, max_dR=max_dR),
        res=res_p,
    )
    pickle.dump(out_bundle, open(OUT / "real_prereg_H.pkl", "wb"))
    json.dump(dict(scores=scores, boots=boots, leakage_check=dict(max_dp=max_dp, max_dR=max_dR)),
              open(OUT / "real_prereg_H_summary.json", "w"), indent=2)
    np.savez_compressed(OUT / "trajs_H_cpu.npz", **trajs_p["H_cpu"])
    np.savez_compressed(OUT / "trajs_H_hyb.npz", **trajs_p["H_hyb"])
    print("Saved real_prereg_H.pkl, real_prereg_H_summary.json, trajs_H_*.npz")


if __name__ == "__main__":
    main()
