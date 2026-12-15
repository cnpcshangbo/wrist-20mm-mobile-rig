#!/usr/bin/env python3
"""Execute the exact locked pre-registered Arm D real-holdout evaluation and save outputs.

Imports the locked, SHA-256-verified run_real_holdout_d.py and combo_solver.py unmodified.
Fixes only the leakage-check comparison mask: toggles ONLY the 1,800 real holdout frames
(hold == True) between NaN and clean GT (while keeping non-holdout ps != 1 frames
consistently NaN in both runs so SIFT keyframe angle checks on non-holdout ps==2 frames
like ep1_B:2290 and ep2_B:340 are matched).
"""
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

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(OUT))
import combo_solver as cs
import run_real_holdout_d as rrd


def run_holdout_clean_check(calib_mode="C_fixcam4_joint", he_mode="orca", edge_sigma_mps2=0.45, span_clip=True):
    """Identical to run_eval(poison=True, modes=('D_cpu',)) EXCEPT real holdout frames (hold==True)
    retain finite ground-truth poses instead of NaN (while non-holdout ps!=1 remain NaN)."""
    t0 = time.time()
    t_all = pq.read_table(cs.ra.PARQUET)
    gw_tbl = {
        "A": np.stack(t_all["observation.gripper_A.pose_world"].to_numpy()),
        "B": np.stack(t_all["observation.gripper_B.pose_world"].to_numpy()),
    }
    ps_all = np.stack(t_all["pose_source"].to_numpy())
    res = {}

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
                hold_real, cfg["hold"], poison=False
            )
            # Keep non-holdout ps!=1 consistently NaN; leave ALL 1,800 holdout frames finite GT!
            non_hold_bad = (~hold_real) & (ps_g != 1)
            d.p[non_hold_bad] = np.nan
            d.R[non_hold_bad] = np.nan
            assert np.all(np.isfinite(d.p[hold_real])) and np.all(np.isfinite(d.R[hold_real]))

            pairs = cs.ic.match(d, frames)
            ext = cs.get_orca_handeye(grip)
            meta = cs.run_arm_c_graph(d, pairs, ext, mode="fixcam4_joint")
            # Exact bridge_from_c_meta steps (keeping non-holdout ps!=1 NaN while holdout is finite GT)
            Rgi = np.array(meta["Rgi"], dtype=np.float64)
            bg = np.array(meta["bg"], dtype=np.float64)
            gain = np.array(meta["gain"], dtype=np.float64)
            Rgc = np.array(meta["Rgc"], dtype=np.float64)
            tgc = np.array(meta["tgc"], dtype=np.float64)
            tgi = np.array(meta["tgi"], dtype=np.float64)
            ba = np.array(meta["ba"], dtype=np.float64)
            gw = np.array(meta["gw"], dtype=np.float64)
            sgn = float(meta["sgn"])
            tc = float(meta["tc"]); ti = float(meta["ti"]); tau = tc + ti
            p_anc, R_anc = cs.rfr.shift_nonhold_poses(d.p, d.R, d.t, d.ok, tc)
            gyro_scaled = d.gyro * gain
            dR_g_or = Rgi @ cs.ra.integrate_gyro_steps(d.u, gyro_scaled, d.t + tau * 1e-3, bias=bg) @ Rgi.T
            R_G_or = R_anc.copy()
            for a0, b0 in d.windows:
                fwd = [R_anc[a0 - 1]]
                for k in range(a0 - 1, b0):
                    fwd.append(fwd[-1] @ dR_g_or[k])
                end = cs.ci.log(fwd[-1].T @ R_anc[b0])
                R_G_or[a0:b0] = np.array(fwd[1:-1]) @ cs.ci.exp(np.arange(1, b0 - a0 + 1)[:, None] / (b0 - a0 + 1) * end)
            dR_c_or = np.einsum("ji,njk,kl->nil", Rgc, dR_g_or, Rgc)
            R_C_or = np.einsum("nij,jk->nik", R_G_or, Rgc)
            a_bar_g, B_bar_g, _, clip = cs.re1.preintegrate_accel_body_triangular(
                d.u, gyro_scaled, d.acc, d.t, tau, bg, Rgi
            )
            bdict = dict(
                p_anc=p_anc, R_anc=R_anc, c_known=p_anc + np.einsum("nij,j->ni", R_anc, tgc),
                R_gc=Rgc, t_gc=tgc, R_G_or=R_G_or, dR_g_or=dR_g_or, R_C_or=R_C_or, dR_c_or=dR_c_or,
                a_bar_g=a_bar_g, B_bar_g=B_bar_g, clip=clip, sgn=sgn, b_a=ba, g_w=gw, t_gi=tgi,
                l_ic=tgc - tgi, tc=tc, ti=ti, tau=tau,
            )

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
                c_opt, R_C_opt, *_ = cs.solve_online_vce_combo(
                    tr, a, b_end, ws, we, d.ok, bdict["c_known"], bdict["R_C_or"], bdict["dR_c_or"],
                    bdict["a_bar_g"], bdict["B_bar_g"], bdict["R_gc"], bdict["sgn"], bdict["b_a"],
                    bdict["g_w"], gw_loc, bdict["l_ic"], d.dt, d.K, d.D,
                    c_init_150=c_pnp, flank_rms_loc=flank_rms,
                    proj_mode="pinhole", huber_acc_mps2=2.0,
                    use_rot_grav_jac=True, use_delta_bg=True, cauchy_scale=1.0,
                    progressive_stage0=True, w_dg_sigma=1.0,
                    gamma_vis=1.5, dg_coeff=1.0, combine_dof36="dof6",
                    w_min=500.0, w_max=25000.0,
                    gyro_sigma_deg=0.15, early_6dof=False, edge_sigma_mps2=edge_sigma_mps2,
                )
                R_G_opt = np.einsum("nij,kj->nik", R_C_opt, bdict["R_gc"])
                p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, bdict["t_gc"])
                p_full = bdict["p_anc"].copy()
                R_full = bdict["R_anc"].copy()
                p_full[a:b_end] = p_G_opt
                R_full[a:b_end] = R_G_opt
                p_ev, R_ev = cs.rfr.shift_holdout_readout(p_full, R_full, t_frames, a, b_end, bdict["tc"])
                res[(ep, grip, a, b_end, "D_cpu")] = dict(p=p_ev, R=R_ev)
    print(f"Holdout-clean parity check finished in {time.time()-t0:.1f}s", flush=True)
    return res


def main():
    out_pkl = OUT / "real_prereg_D.pkl"
    assert not out_pkl.exists(), f"Refusing to overwrite existing {out_pkl}!"
    rrd.verify_prereg_hashes()
    print(f"\nSTART UTC: {datetime.now(timezone.utc).isoformat()}", flush=True)

    print("\n=== PRE-REGISTERED REAL-HOLDOUT RUN (NaN-poisoned ~ok) ===", flush=True)
    res_p, trajs_p, calib_log = rrd.run_eval(
        poison=True, modes=("D_cpu", "D_hyb"),
        calib_mode="C_fixcam4_joint", he_mode="orca",
        edge_sigma_mps2=0.45, span_clip=True,
    )

    print("\n=== ZERO-HOLDOUT-LEAKAGE CHECK (hold=NaN vs hold=clean GT) ===", flush=True)
    res_c = run_holdout_clean_check(
        calib_mode="C_fixcam4_joint", he_mode="orca", edge_sigma_mps2=0.45, span_clip=True,
    )
    max_dp, max_dR = 0.0, 0.0
    for k, vc in res_c.items():
        vp = res_p[k]
        max_dp = max(max_dp, float(np.max(np.abs(vp["p"] - vc["p"]))))
        max_dR = max(max_dR, float(np.max(np.abs(vp["R"] - vc["R"]))))
    print(f"[NaN-poison vs Holdout-Clean parity (D_cpu, 12 windows)] max|dp|={max_dp:.3e} m, max|dR|={max_dR:.3e}", flush=True)
    assert max_dp == 0.0 and max_dR == 0.0

    scores = {}
    for m in ("D_cpu", "D_hyb"):
        scores[m] = rrd.score_mode(res_p, trajs_p[m], m)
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
            val = float(v["mean"]) if isinstance(v, dict) else float(v)
            parts = k.split("_")
            if len(parts) == 3 and parts[2].isdigit():
                a0 = int(parts[2])
                wm_armc[f"{parts[0]}_{parts[1]} [{a0},{a0+150})"] = val
            else:
                wm_armc[k] = val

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
                    win12=rrd.paired_bootstrap_12(scores[m]["windows"], rwm),
                    block=rrd.exact_block_bootstrap_arm4(scores[m]["windows"], rwm),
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
