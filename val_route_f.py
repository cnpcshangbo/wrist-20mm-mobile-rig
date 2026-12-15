"""Route F (arm-3 code, unmodified solver) evaluated under a configurable window set.
  --windows pseudo : score ONLY the 8 ep1 pseudo-holdout windows carved from non-holdout frames
                     (real holdout windows are additionally masked out of all calibration/anchors).
  --windows real   : the official 12 holdout windows (identical to arm 3's pipeline).
Saves per-window trajectories + solver diagnostics so selection rules can be applied offline.
Route G (2026-12-14) is this harness with the IMU accelerometer weight chosen on the pseudo
validation windows only (see PREREGISTRATION.md): G-CPU = --windows real --td 4 --configs cpu:20000,
G+ = --windows real --td 0 --configs hyb:12000. The solver itself is Route F, unmodified."""
import argparse, json, pickle, time
import numpy as np, pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot
from val_common import *
import route_a_wrist_map_pnp as ra
import route_d_vggt_gyro_ba as rd
import route_e_spherical_viba as re1
import route_e_v2 as re2
import route_f_precision_viba as rf
import route_f_refine as rfr
VGGT_REAL = VGGT_CACHE  # cached VGGT-1B outputs for the real holdout windows (WRIST_VGGT_CACHE)

ap = argparse.ArgumentParser()
ap.add_argument("--windows", choices=["pseudo", "real"], required=True)
ap.add_argument("--td", type=float, required=True)
ap.add_argument("--configs", default="hyb:500,hyb:700,hyb:850,hyb:1000,cpu:500,cpu:700,cpu:850,cpu:1000")
ap.add_argument("--tag", default="")
args = ap.parse_args()
pseudo = args.windows == "pseudo"

t_all = pq.read_table(ra.PARQUET)
gw = {"A": np.stack(t_all["observation.gripper_A.pose_world"].to_numpy()), "B": np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())}
ps_all = np.stack(t_all["pose_source"].to_numpy())
tgc_d = json.load(open(ORCA / "tgc_sampson.json"))
Tgc = {g: (np.array(tgc_d[f"ep1_{g}"]["R_gc"]), np.array(tgc_d[f"ep1_{g}"]["t_gc_mm"]) / 1000.0) for g in "AB"}
cfgs = [(c.split(":")[0], float(c.split(":")[1])) for c in args.configs.split(",")]
eps = ["ep1"] if pseudo else ["ep1", "ep2"]
out = {"args": vars(args), "res": {}}
t0 = time.time()
for ep in eps:
    cfg = ra.EP_CFG[ep]; off, n = cfg["off"], cfg["n"]
    t_frames = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")["t_rel_s"].to_numpy()
    dt = float(np.median(np.diff(t_frames)))
    for grip in "AB":
        frames = ra.load_video_gray(grip, off, n)
        P = gw[grip][off:off+n]; p_ref = P[:, :3].copy(); R_ref = Rot.from_quat(P[:, 3:7]).as_matrix()
        ps_g = ps_all[off:off+n, 0 if grip == "A" else 1]
        hold_real, hold, non_hold = masks(ep, cfg, ps_g, pseudo)
        wins = PSEUDO[ep] if pseudo else cfg["hold"]
        all_hold_wins = cfg["hold"] + (PSEUDO[ep] if pseudo else [])
        # poison every masked frame (real + pseudo) before anything touches it
        p_in = p_ref.copy(); R_in = R_ref.copy(); p_in[hold] = np.nan; R_in[hold] = np.nan
        p_anc, R_anc = rfr.shift_nonhold_poses(p_in, R_in, t_frames, non_hold, args.td)
        K, D = ra.load_calib_640(grip); R_gc, t_gc = Tgc[grip]
        _, _, R_rect, _, _ = rd.make_undistort_maps_clean(K, D, ra.MASK_X[grip])
        imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[grip]}.parquet")
        t_imu = imu["t_rel_s"].to_numpy()
        gyro = np.column_stack([imu[f"gyro_{a}"].to_numpy() for a in "xyz"])
        acc = np.column_stack([imu[f"accel_{a}"].to_numpy() for a in "xyz"])
        R_G_or, dR_g_or, td_g, R_gi, b_g, _ = re1.fit_gyro_robust_and_endpoint_bias(R_anc, t_imu, gyro, t_frames, non_hold, sorted(all_hold_wins), "orca_gyro")
        dR_c_or = np.einsum("ji,njk,kl->nil", R_gc, dR_g_or, R_gc)
        R_C_or = np.einsum("nij,jk->nik", R_G_or, R_gc)
        R_Cv_or = np.einsum("nij,kj->nik", R_C_or, R_rect)
        a_bar_g, B_bar_g, _, clip = re1.preintegrate_accel_body_triangular(t_imu, gyro, acc, t_frames, td_g, b_g, R_gi)
        sgn, b_a, g_w, t_gi, accres = re1.fit_accel_lever_model(p_anc, R_anc, a_bar_g, B_bar_g, dt, non_hold, clip)
        l_ic = t_gc - t_gi
        c_known = p_anc + np.einsum("nij,j->ni", R_anc, t_gc)
        print(f"[{ep}_{grip}] td_cam={args.td:+.1f} gyro_td={td_g:+.1f} t_gi={np.round(t_gi*1000,1)} accres={accres:.3f} ({time.time()-t0:.0f}s)", flush=True)
        for a, b in wins:
            ws, we = max(0, a - 120), min(n, b + 120)
            tr = rf.build_exact_orca_tracks_uv(frames, ws, we, K, D, ra.MASK_X[grip], R_C_or, gyro_klt_fixed=True, dR_cam_gyro=dR_c_or)
            idx_all, is_anc = window_index(a, b, n, non_hold)
            zp = (VGGT_PSEUDO_CACHE / f"vggt_{ep}_{grip}_{a}_{b}.npz") if pseudo else (VGGT_REAL / f"vggt_{ep}_{grip}_{a}_{b}.npz")
            z = np.load(zp)
            if "idx_all" in z: assert list(z["idx_all"]) == idx_all
            cv, _, _, vd = rd.align_vggt_with_gyro(z["c_vggt"], z["R_cw_vggt"], R_Cv_or[idx_all], c_known[np.array(idx_all)[is_anc]], is_anc, idx_all, a, b, c_known)
            tr5 = [[(o[0], o[4], o[5], o[3], None) for o in t] for t in tr]
            c_pnp = re2.init_cpu_pnp_smooth(tr5, a, b, non_hold, c_known, R_C_or, K, D)
            for mode, w in cfgs:
                hyb = mode == "hyb"
                c_opt, R_C_opt, npts, nobs, medpx, dg, dbg = rf.solve_route_f(
                    tr, a, b, ws, we, non_hold, c_known, R_C_or, dR_c_or, a_bar_g, B_bar_g, R_gc, sgn, b_a, g_w, l_ic, dt, K, D,
                    c_init_150=(cv if hyb else c_pnp), c_vggt_150=(cv if hyb else None), vggt_rot_dis_150=(vd if hyb else None),
                    vggt_step_sigma_m=(0.035 if hyb else 0.0), proj_mode="pinhole", w_acc_imu=w, huber_acc_mps2=2.0,
                    use_rot_grav_jac=True, use_delta_bg=True, cauchy_scale=1.0, progressive_stage0=(not hyb), w_dg_sigma=1.0)
                R_G_opt = np.einsum("nij,kj->nik", R_C_opt, R_gc)
                p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, t_gc)
                p_full = p_anc.copy(); R_full = R_anc.copy(); p_full[a:b] = p_G_opt; R_full[a:b] = R_G_opt
                p_ev, R_ev = rfr.shift_holdout_readout(p_full, R_full, t_frames, a, b, args.td)
                assert np.all(np.isfinite(p_ev))
                e = np.linalg.norm(p_ev - p_ref[a:b], axis=1) * 1000
                out["res"][(ep, grip, a, b, mode, w)] = dict(p=p_ev, R=R_ev, ref=p_ref[a:b], ps=ps_g[a:b], err=e, mean=float(e.mean()),
                    npts=npts, nobs=nobs, medpx=medpx, dg=dg, dbg=dbg, c_vggt=cv, c_pnp=c_pnp)
                print(f"  {ep}_{grip} [{a},{b}) {mode}:{w:.0f} mean={e.mean():6.2f} npts={npts} medpx={medpx:.2f}", flush=True)
pickle.dump(out, open(OUT / f"val_{args.windows}_td{args.td:+.0f}{args.tag}.pkl", "wb"))
print(f"done {time.time()-t0:.0f}s")
