#!/usr/bin/env python3
"""Single pre-registered real-holdout evaluation for Arm D (D-CPU primary, D+ secondary).

Runs strictly according to PREREGISTRATION_D.md (SHA-256 verified before execution).
Refuses to overwrite existing real_prereg_D.pkl.
Performs full-precision NaN-poison vs clean leakage verification (max|dp| == 0, max|dR| == 0)
and computes paired bootstrap CIs (both 20k window bootstrap and Arm C's exact 1,024-resample
episode-stratified block bootstrap) against H-CPU, H+, Arm C, G-CPU, G+, F-CPU, F+.
"""
import hashlib
import json
import os
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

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
ARM_A = Path(os.environ.get("WRIST_ARM_A_DIR", OUT))               # real_prereg_H.pkl (bootstrap only, optional)
ARM_C = Path(os.environ.get("WRIST_ARM_C_DIR", SCRIPT_DIR))        # real/score.json (bootstrap only, optional)
VGGT_REAL = Path(os.environ.get("WRIST_VGGT_CACHE", WORK / "self-anchored" / "vggt_cache"))

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(OUT))
import combo_solver as cs


def verify_prereg_hashes():
    expected = {}
    for line in ((SCRIPT_DIR if (SCRIPT_DIR / "PREREGISTRATION_D.sha256").exists() else OUT) / "PREREGISTRATION_D.sha256").read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        h, fn = line.split()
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
    is_anc = np.array([True] * len(pre) + [False] * len(mid) + [True] * len(post))
    return idx_all, is_anc


def run_eval(poison=True, modes=("D_cpu", "D_hyb"), calib_mode="C_fixcam4_joint",
             he_mode="orca", edge_sigma_mps2=0.45, span_clip=True,
             gyro_sigma_deg=0.15, early_6dof=False):
    t0 = time.time()
    t_all = pq.read_table(cs.ra.PARQUET)
    gw_tbl = {
        "A": np.stack(t_all["observation.gripper_A.pose_world"].to_numpy()),
        "B": np.stack(t_all["observation.gripper_B.pose_world"].to_numpy()),
    }
    ps_all = np.stack(t_all["pose_source"].to_numpy())

    res = {}
    trajs = {m: {} for m in modes}
    calib_log = {}
    ep1_ext = {}

    for ep in ("ep1", "ep2"):
        cfg = cs.ra.EP_CFG[ep]
        off, n = cfg["off"], cfg["n"]
        t_frames = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")["t_rel_s"].to_numpy()
        hold_real = np.zeros(n, dtype=bool)
        for a, b in cfg["hold"]:
            hold_real[a:b] = True

        for grip in "AB":
            cv2.setRNGSeed(0)
            frames = cs.ra.load_video_gray(grip, off, n)
            P = gw_tbl[grip][off:off + n]
            p_ref = P[:, :3].copy()
            R_ref = Rot.from_quat(P[:, 3:7]).as_matrix()
            ps_g = ps_all[off:off + n, 0 if grip == "A" else 1]

            imu = pq.read_table(f"{cfg['dir']}/imu/{cs.ra.IMU_KEY[grip]}.parquet")
            t_imu = imu["t_rel_s"].to_numpy()
            gyro = np.column_stack([imu[f"gyro_{ax}"].to_numpy() for ax in "xyz"])
            acc = np.column_stack([imu[f"accel_{ax}"].to_numpy() for ax in "xyz"])

            d = cs.make_dataset_ns(
                ep, grip, "real", p_ref, R_ref, ps_g, t_frames, t_imu, gyro, acc,
                hold_real, cfg["hold"], poison=poison
            )

            pairs = cs.ic.match(d, frames) if calib_mode != "H_base" or he_mode == "c_masked" else None
            if he_mode == "orca":
                ext = cs.get_orca_handeye(grip)
            elif he_mode == "c_masked":
                if ep == "ep1":
                    ext = cs.ic.handeye(d, pairs)
                    ext["source"] = "c_masked"
                    ep1_ext[grip] = ext
                else:
                    ext = ep1_ext[grip]
            else:
                raise ValueError(he_mode)

            bdict = cs.build_calibration_bundle(d, ext, calib_mode, pairs=pairs)
            c_meta = bdict.get("c_meta")
            calib_log[f"{ep}_{grip}"] = dict(
                calib_mode=calib_mode, he_mode=he_mode,
                tc=float(bdict["tc"]), ti=float(bdict["ti"]), tau=float(bdict["tau"]),
                tgi_mm=(bdict["t_gi"] * 1000.0).round(3).tolist(),
                tgi_norm_mm=round(float(np.linalg.norm(bdict["t_gi"]) * 1000.0), 3),
                tgc_mm=(bdict["t_gc"] * 1000.0).round(3).tolist(),
                ba=bdict["b_a"].round(5).tolist(),
                bg_dps=(np.degrees(bdict["b_g"])).round(4).tolist(),
                gw=bdict["g_w"].round(5).tolist(),
                sd5=(np.array(c_meta["sd"][:5]).round(4).tolist() if c_meta is not None else None),
                stats=(c_meta["stats"] if c_meta is not None else None),
                nknots=(int(c_meta["nknots"]) if c_meta is not None else None),
                npoints=(int(c_meta["npoints"]) if c_meta is not None else None),
            )
            if poison:
                sd_s = calib_log[f"{ep}_{grip}"]["sd5"]
                print(
                    f"[Calib {ep}_{grip}] tc={bdict['tc']:+.3f}ms ti={bdict['ti']:+.3f}ms "
                    f"tau={bdict['tau']:+.3f}ms tgi={np.round(bdict['t_gi']*1000, 2)}mm "
                    f"(|tgi|={np.linalg.norm(bdict['t_gi'])*1000:.2f}mm) sd5={sd_s}",
                    flush=True,
                )

            _, _, R_rect, _, _ = cs.rd.make_undistort_maps_clean(d.K, d.D, cs.ra.MASK_X[grip])
            R_Cv_or = np.einsum("nij,kj->nik", bdict["R_C_or"], R_rect)
            p_full_mode = {m: p_ref.copy() for m in modes}

            for a, b_end in cfg["hold"]:
                ws, we = cs.get_window_span(d, a, b_end, span_clip=span_clip)
                cv2.setRNGSeed(0)
                tr = cs.rf.build_exact_orca_tracks_uv(
                    frames, ws, we, d.K, d.D, cs.ra.MASK_X[grip], bdict["R_C_or"],
                    gyro_klt_fixed=True, dR_cam_gyro=bdict["dR_c_or"]
                )
                gw_loc, flank_rms = cs.compute_flank_noise_and_gravity(
                    bdict["p_anc"], bdict["R_anc"], bdict["a_bar_g"], bdict["B_bar_g"],
                    bdict["clip"], bdict["sgn"], bdict["b_a"], bdict["g_w"], bdict["t_gi"],
                    d.dt, d.ok, ws, we
                )
                tr5 = [[(o[0], o[4], o[5], o[3], None) for o in t] for t in tr]
                c_pnp = cs.re2.init_cpu_pnp_smooth(tr5, a, b_end, d.ok, bdict["c_known"], bdict["R_C_or"], d.K, d.D)

                cv, vd = None, None
                if any(m.endswith("hyb") for m in modes):
                    idx_all, is_anc = window_index(a, b_end, n, d.ok)
                    z = np.load(VGGT_REAL / f"vggt_{ep}_{grip}_{a}_{b_end}.npz")
                    cv, _, _, vd = cs.rd.align_vggt_with_gyro(
                        z["c_vggt"], z["R_cw_vggt"], R_Cv_or[idx_all],
                        bdict["c_known"][np.array(idx_all)[is_anc]], is_anc, idx_all, a, b_end, bdict["c_known"]
                    )

                for m in modes:
                    hyb = m.endswith("hyb")
                    c_opt, R_C_opt, npts, nobs, medpx, dg, dbg, diag = cs.solve_online_vce_combo(
                        tr, a, b_end, ws, we, d.ok, bdict["c_known"], bdict["R_C_or"], bdict["dR_c_or"],
                        bdict["a_bar_g"], bdict["B_bar_g"], bdict["R_gc"], bdict["sgn"], bdict["b_a"],
                        bdict["g_w"], gw_loc, bdict["l_ic"], d.dt, d.K, d.D,
                        c_init_150=(cv if hyb else c_pnp), flank_rms_loc=flank_rms,
                        c_vggt_150=(cv if hyb else None), vggt_rot_dis_150=(vd if hyb else None),
                        vggt_step_sigma_m=(0.035 if hyb else 0.0),
                        proj_mode="pinhole", huber_acc_mps2=2.0,
                        use_rot_grav_jac=True, use_delta_bg=True, cauchy_scale=1.0,
                        progressive_stage0=(not hyb), w_dg_sigma=1.0,
                        gamma_vis=1.5, dg_coeff=1.0, combine_dof36="dof6",
                        w_min=500.0, w_max=25000.0,
                        gyro_sigma_deg=gyro_sigma_deg, early_6dof=early_6dof,
                        edge_sigma_mps2=edge_sigma_mps2,
                    )
                    R_G_opt = np.einsum("nij,kj->nik", R_C_opt, bdict["R_gc"])
                    p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, bdict["t_gc"])
                    p_full = bdict["p_anc"].copy()
                    R_full = bdict["R_anc"].copy()
                    p_full[a:b_end] = p_G_opt
                    R_full[a:b_end] = R_G_opt
                    p_ev, R_ev = cs.rfr.shift_holdout_readout(p_full, R_full, t_frames, a, b_end, bdict["tc"])
                    assert np.all(np.isfinite(p_ev)) and np.all(np.isfinite(R_ev))
                    p_full_mode[m][a:b_end] = p_ev

                    e_mm = np.linalg.norm(p_ev - p_ref[a:b_end], axis=1) * 1000.0
                    rot_err = cs.re1.rot_angle_deg(R_ev, R_ref[a:b_end])
                    z_w = bdict["g_w"] / np.linalg.norm(bdict["g_w"])
                    g_est = np.einsum("nji,j->ni", R_ev, z_w)
                    g_gt = np.einsum("nji,j->ni", R_ref[a:b_end], z_w)
                    tilt_err = np.degrees(np.arccos(np.clip(np.sum(g_est * g_gt, axis=1), -1.0, 1.0)))

                    res[(ep, grip, a, b_end, m)] = dict(
                        p=p_ev, R=R_ev, ref=p_ref[a:b_end], ps=ps_g[a:b_end],
                        err=e_mm, mean=float(e_mm.mean()),
                        rot_med=float(np.median(rot_err)), rot_max=float(np.max(rot_err)),
                        tilt_max=float(np.max(tilt_err)),
                        npts=int(npts), nobs=int(nobs), medpx=float(medpx),
                        dg=dg, dbg=dbg, flank_rms=float(flank_rms), diag=diag,
                        ws=int(ws), we=int(we),
                    )
                    if poison:
                        wh = [int(round(x)) for x in diag["w_hist"]]
                        v3 = diag["v3"]
                        print(
                            f"  [{m:5s}] {ep}_{grip} [{a:4d},{b_end:4d}) err={e_mm.mean():6.2f}mm "
                            f"rot_med={np.median(rot_err):4.2f}deg tilt_max={np.max(tilt_err):4.2f}deg "
                            f"dg={np.linalg.norm(dg):.2f}(ex={v3['dg_ex_norm']:.2f}) "
                            f"dbg={np.degrees(np.linalg.norm(dbg)):.2f}deg/s "
                            f"s_vce3={v3['sig_a_vce']:.3f} s_mse3={v3['sig_a_mse']:.3f} r3={v3['r_eff_acc']:.0f} "
                            f"w_hist={wh}",
                            flush=True,
                        )
            for m in modes:
                trajs[m][f"{ep}_{grip}_est"] = p_full_mode[m]
                trajs[m][f"{ep}_{grip}_ref"] = p_ref
    print(f"Eval (poison={poison}, {calib_mode}, edge={edge_sigma_mps2}) finished in {time.time()-t0:.1f}s", flush=True)
    return res, trajs, calib_log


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
        per_arm=[round(x, 4) for x in am],
        arm4=round(float(np.mean(am)), 4),
        arm4_ps1=round(float(np.mean(am_ps1)), 4),
        pooled=round(float(np.mean(list(wm.values()))), 4),
        rms4=round(rms4, 4),
        med4=round(med4, 4),
        lt20=sum(x < 20.0 for x in wm.values()),
        teleports=tele,
        peak_speed_mps=round(peak_sp, 4),
        windows={k: round(x, 4) for k, x in sorted(wm.items())},
    )


def paired_bootstrap_12(w_new, w_old, n_boot=20000, seed=0):
    rng = np.random.default_rng(seed)
    keys = sorted(w_new.keys())
    d = np.array([w_new[k] - w_old[k] for k in keys])
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return dict(
        pooled_diff=round(float(d.mean()), 4),
        ci95=[round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)],
        n_improved=int((d < 0).sum()),
        n_total=len(d),
    )


def exact_block_bootstrap_arm4(w_new, w_old):
    """Exact 4^4 * 2^2 = 1,024 ordered episode-stratified wrist-paired block bootstrap (Arm C protocol)."""
    ep1_starts = ["[300,450)", "[900,1050)", "[1500,1650)", "[2100,2250)"]
    ep2_starts = ["[100,250)", "[350,500)"]
    d1 = np.array([0.5 * ((w_new[f"ep1_A {s}"] - w_old[f"ep1_A {s}"]) + (w_new[f"ep1_B {s}"] - w_old[f"ep1_B {s}"])) for s in ep1_starts])
    d2 = np.array([0.5 * ((w_new[f"ep2_A {s}"] - w_old[f"ep2_A {s}"]) + (w_new[f"ep2_B {s}"] - w_old[f"ep2_B {s}"])) for s in ep2_starts])
    # Equal 4-arm mean diff = 0.5 * mean(d1) + 0.5 * mean(d2)
    vals = []
    for i0 in range(4):
        for i1 in range(4):
            for i2 in range(4):
                for i3 in range(4):
                    m1 = 0.25 * (d1[i0] + d1[i1] + d1[i2] + d1[i3])
                    for j0 in range(2):
                        for j1 in range(2):
                            m2 = 0.5 * (d2[j0] + d2[j1])
                            vals.append(0.5 * (m1 + m2))
    vals = np.array(vals)
    obs = 0.5 * (d1.mean() + d2.mean())
    return dict(
        arm4_diff=round(float(obs), 4),
        block_ci95=[round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)],
    )


def main():
    out_pkl = OUT / "real_prereg_D.pkl"
    assert not out_pkl.exists(), f"Refusing to overwrite existing {out_pkl}!"
    verify_prereg_hashes()
    print(f"\nSTART UTC: {datetime.now(timezone.utc).isoformat()}", flush=True)

    print("\n=== PRE-REGISTERED REAL-HOLDOUT RUN (NaN-poisoned) ===", flush=True)
    res_p, trajs_p, calib_log = run_eval(
        poison=True, modes=("D_cpu", "D_hyb"),
        calib_mode="C_fixcam4_joint", he_mode="orca",
        edge_sigma_mps2=0.45, span_clip=True,
    )

    print("\n=== CLEAN RUN FOR BIT-IDENTICAL ZERO-LEAKAGE CHECK (D_cpu) ===", flush=True)
    res_c, _, _ = run_eval(
        poison=False, modes=("D_cpu",),
        calib_mode="C_fixcam4_joint", he_mode="orca",
        edge_sigma_mps2=0.45, span_clip=True,
    )
    max_dp, max_dR = 0.0, 0.0
    for k, vc in res_c.items():
        vp = res_p[k]
        max_dp = max(max_dp, float(np.max(np.abs(vp["p"] - vc["p"]))))
        max_dR = max(max_dR, float(np.max(np.abs(vp["R"] - vc["R"]))))
    print(f"[NaN-poison vs Clean parity (D_cpu, 12 windows)] max|dp|={max_dp:.3e} m, max|dR|={max_dR:.3e}", flush=True)
    assert max_dp == 0.0 and max_dR == 0.0

    scores = {}
    for m in ("D_cpu", "D_hyb"):
        scores[m] = score_mode(res_p, trajs_p[m], m)
        print(f"\n>>> {m}: { {k: v for k, v in scores[m].items() if k != 'windows'} }")
        print(f"    windows: {scores[m]['windows']}")

    # Bootstrap CIs vs prior routes need their result pickles, which are
    # not in the public repo; set WRIST_REF_PICKLE_DIR / WRIST_ARM_A_DIR /
    # WRIST_ARM_C_DIR to the lab scratch dirs to reproduce them. Without
    # them the headline scores above still stand and boots stays empty.
    boots = {}
    try:
        # Paired bootstrap CIs vs Arm A (H-CPU, H+), Arm C, Arm 4 (G-CPU, G+), Arm 3 (F-CPU, F+)
        h_d = pickle.load((ARM_A / "real_prereg_H.pkl").open("rb"))["res"]
        wm_hcpu = {f"{k[0]}_{k[1]} [{k[2]},{k[3]})": float(v["mean"]) for k, v in h_d.items() if k[4] == "H_cpu"}
        wm_hhyb = {f"{k[0]}_{k[1]} [{k[2]},{k[3]})": float(v["mean"]) for k, v in h_d.items() if k[4] == "H_hyb"}

        c_sc = json.loads((ARM_C / "real" / "score.json").read_text())
        wm_armc = {}
        for k, v in c_sc["windows"].items():
            # Format in Arm C score.json may be e.g. 'ep1_A_0300' or similar; inspect cleanly
            parts = k.split("_")
            if len(parts) == 3 and parts[2].isdigit():
                a0 = int(parts[2])
                wm_armc[f"{parts[0]}_{parts[1]} [{a0},{a0+150})"] = float(v)
            else:
                wm_armc[k] = float(v)

        g_cpu_d = pickle.load((CLAUDE / "val_real_td+4_G_cpu.pkl").open("rb"))["res"]
        g_hyb_d = pickle.load((CLAUDE / "val_real_td+0_G_hyb.pkl").open("rb"))["res"]
        sens_d = pickle.load((CLAUDE / "val_real_td+4_sens.pkl").open("rb"))["res"]
        def extract_wm(d, mode, w):
            return {f"{k[0]}_{k[1]} [{k[2]},{k[3]})": float(v["mean"]) for k, v in d.items() if (k[4], k[5]) == (mode, w)}
        wm_gcpu = extract_wm(g_cpu_d, "cpu", 20000.0)
        wm_ghyb = extract_wm(g_hyb_d, "hyb", 12000.0)
        wm_fcpu = extract_wm(sens_d, "cpu", 850.0)
        wm_fhyb = extract_wm(sens_d, "hyb", 700.0)

        boots = {}
        refs = [("H_cpu", wm_hcpu), ("H_hyb", wm_hhyb), ("G_cpu", wm_gcpu), ("G_hyb", wm_ghyb), ("F_cpu", wm_fcpu), ("F_hyb", wm_fhyb)]
        if set(wm_armc.keys()) == set(wm_hcpu.keys()):
            refs.append(("Arm_C", wm_armc))
        for m in ("D_cpu", "D_hyb"):
            for rname, rwm in refs:
                key = f"{m}_vs_{rname}"
                boots[key] = dict(
                    win12=paired_bootstrap_12(scores[m]["windows"], rwm),
                    block=exact_block_bootstrap_arm4(scores[m]["windows"], rwm),
                )

    except FileNotFoundError as e:
        print(f"[bootstrap skipped] prior-route reference not found: {e}", flush=True)
        boots = {}
    print("\n=== PAIRED BOOTSTRAP CIs ===")
    for k, v in boots.items():
        print(f"  {k:16s}: win12={v['win12']} | block={v['block']}")

    out_bundle = dict(
        utc_done=datetime.now(timezone.utc).isoformat(),
        scores=scores, boots=boots, calib_log=calib_log,
        leakage_check=dict(max_dp=max_dp, max_dR=max_dR),
        res=res_p,
    )
    with out_pkl.open("wb") as f:
        pickle.dump(out_bundle, f, protocol=5)
    (OUT / "real_prereg_D_summary.json").write_text(json.dumps(dict(
        utc_done=out_bundle["utc_done"],
        scores=scores, boots=boots, calib_log=calib_log,
        leakage_check=dict(max_dp=max_dp, max_dR=max_dR),
    ), indent=2) + "\n")
    np.savez_compressed(OUT / "trajs_D_cpu.npz", **trajs_p["D_cpu"])
    np.savez_compressed(OUT / "trajs_D_hyb.npz", **trajs_p["D_hyb"])
    print(f"END UTC: {datetime.now(timezone.utc).isoformat()}", flush=True)
    print("Saved real_prereg_D.pkl, real_prereg_D_summary.json, trajs_D_*.npz", flush=True)


if __name__ == "__main__":
    main()
