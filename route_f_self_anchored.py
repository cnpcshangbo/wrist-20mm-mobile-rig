#!/usr/bin/env python3
"""Fully Self-Anchored End-to-End Route F+ (Hybrid) & Route F-CPU (Pure-CPU) Wrist Tracking
with ZERO dataset Hw dependency (and optional ZERO dataset cube dependency via self_cube_gyro!).

Re-calibrates T_gc (Sampson), wrist gyro (td, R_gi, bias), and wrist lever-arm Forster
triangular-preintegrated accelerometer (sgn, b_a, g_w, t_gi) strictly inside the self-anchored
world frame W_self on non-holdout frames, then runs our winning Route F solver using ONLY
read-only cached raw VGGT outputs (for Hybrid) or ZERO VGGT / ZERO GPU (for Pure-CPU).

Evaluates all four honest zero-holdout-fitting comparators + exact algebraic floor decomposition:
  1. World-SE(3) (1 rigid alignment/episode fit strictly on non-holdout cube frames, scale=1)
  2. World-Sim(3) (1 Sim(3)/episode fit strictly on non-holdout cube frames)
  3. In-Head-Frame (G^{H_self} vs G^{H_ref}, ZERO Hw in estimator OR GT, ZERO alignment!)
  4. Local-13s-Flank SE(3) (rigid SE(3) fit strictly on local non-holdout flanks [a-120,a) U [b,b+120))
  5. Exact vector decomposition: e_total = e_wrist (In-Head) + e_head (0.0 mm oracle-wrist floor)
"""
import argparse
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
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
SELF_ROOT = Path(_os.environ.get("WRIST_SELF_ROOT", WORK / "self-anchored"))
SELF_CUBE_DIR = Path(_os.environ.get("WRIST_SELF_CUBE_DIR", WORK / "self_cube"))
OUT = OUT / "self_anchored"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ORCA))
import route_a_wrist_map_pnp as ra
import route_d_vggt_gyro_ba as rd
import route_e_spherical_viba as re1
import route_e_v2 as re2
import route_f_precision_viba as rf
import route_f_refine as rfr


def umeyama(src, dst, with_scale=True):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    X, Y = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(X.T @ Y / len(src))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    s = float((S * [1.0, 1.0, d]).sum() / max((X ** 2).sum() / len(src), 1e-12)) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def rot_err_deg_vec(Ra, Rb):
    dR = Ra.swapaxes(1, 2) @ Rb
    return np.degrees(np.arccos(np.clip((dR[:, 0, 0] + dR[:, 1, 1] + dR[:, 2, 2] - 1.0) * 0.5, -1.0, 1.0)))


def compose_gripper_world(H, Gh):
    pH = H[:, :3]; RH = Rot.from_quat(H[:, 3:7]).as_matrix()
    pG = pH + np.einsum("nij,nj->ni", RH, Gh[:, :3])
    RG = np.einsum("nij,njk->nik", RH, Rot.from_quat(Gh[:, 3:7]).as_matrix())
    return pG, RG


def stat_dict(err_mm, rot_deg=None):
    d = {
        "mean_mm": round(float(np.mean(err_mm)), 2),
        "rms_mm": round(float(np.sqrt(np.mean(err_mm ** 2))), 2),
        "med_mm": round(float(np.median(err_mm)), 2),
        "p90_mm": round(float(np.percentile(err_mm, 90)), 2),
        "max_mm": round(float(np.max(err_mm)), 2),
    }
    if rot_deg is not None:
        d["rot_med_deg"] = round(float(np.median(rot_deg)), 2)
    return d


def calibrate_tgc_sampson_self(p_G, R_G, non_hold, frames_gray, K, D, mask_x):
    """Sampson hand-eye T_gc strictly inside W_self on ep1 non-holdout frames (zero tgc_sampson.json reuse!)."""
    n = len(p_G)
    sift = cv2.SIFT_create(nfeatures=1200)
    mask = np.zeros((400, 640), dtype=np.uint8)
    mask[:, :mask_x] = 255
    bf = cv2.BFMatcher(cv2.NORM_L2)
    pairs, w_c, w_g = [], [], []
    for f1 in range(0, n - 12, 15):
        f2 = f1 + 10
        if not (non_hold[f1] and non_hold[f2]):
            continue
        dR_g = R_G[f1].T @ R_G[f2]
        ang_g = np.degrees(np.linalg.norm(Rot.from_matrix(dR_g).as_rotvec()))
        if np.linalg.norm(p_G[f2] - p_G[f1]) < 0.03:
            continue
        kp1, d1 = sift.detectAndCompute(frames_gray[f1], mask)
        kp2, d2 = sift.detectAndCompute(frames_gray[f2], mask)
        if d1 is None or d2 is None or len(kp1) < 30 or len(kp2) < 30:
            continue
        ms = [m for m, nn in bf.knnMatch(d1, d2, k=2) if m.distance < 0.72 * nn.distance]
        if len(ms) < 25:
            continue
        r1 = ra.undistort_kb_rays(np.array([kp1[m.queryIdx].pt for m in ms]), K, D)
        r2 = ra.undistort_kb_rays(np.array([kp2[m.trainIdx].pt for m in ms]), K, D)
        okz = (r1[:, 2] > 0.25) & (r2[:, 2] > 0.25)
        p1 = r1[okz, :2] / r1[okz, 2:3]; p2 = r2[okz, :2] / r2[okz, 2:3]
        if len(p1) < 25:
            continue
        try:
            E, inl = cv2.findEssentialMat(p1, p2, np.eye(3), cv2.RANSAC, 0.999, 0.003)
        except cv2.error:
            continue
        if E is None or inl is None or int(inl.sum()) < 20:
            continue
        n_in, R_21, _, _ = cv2.recoverPose(E, p1, p2, np.eye(3), mask=inl)
        if n_in < 20:
            continue
        inl_b = inl.ravel().astype(bool)
        pairs.append((f1, f2, r1[okz][inl_b], r2[okz][inl_b]))
        if ang_g >= 4.0:
            w_c.append(Rot.from_matrix(R_21.T).as_rotvec())
            w_g.append(Rot.from_matrix(dR_g).as_rotvec())
    w_c, w_g = np.array(w_c), np.array(w_g)
    U, _, Vt = np.linalg.svd(w_g.T @ w_c)
    R_gc0 = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt

    def sampson_res(x):
        R_gc = R_gc0 @ Rot.from_rotvec(x[:3]).as_matrix()
        t_gc = x[3:6]
        errs = []
        for f1, f2, u1, u2 in pairs:
            R1 = R_G[f1] @ R_gc; c1 = p_G[f1] + R_G[f1] @ t_gc
            R2 = R_G[f2] @ R_gc; c2 = p_G[f2] + R_G[f2] @ t_gc
            R21 = R2.T @ R1; t21 = R2.T @ (c1 - c2)
            t21 = t21 / max(np.linalg.norm(t21), 1e-5)
            tx = np.array([[0, -t21[2], t21[1]], [t21[2], 0, -t21[0]], [-t21[1], t21[0], 0]])
            E = tx @ R21
            Eu1 = u1 @ E.T; Etu2 = u2 @ E
            num = (u2 * Eu1).sum(1)
            den = np.sqrt(np.maximum(Eu1[:, 0]**2 + Eu1[:, 1]**2 + Etu2[:, 0]**2 + Etu2[:, 1]**2, 1e-12))
            errs.append((num / den) * K[0, 0])
        return np.concatenate(errs)

    sol = least_squares(sampson_res, np.zeros(6), loss="huber", f_scale=1.0, max_nfev=200)
    return R_gc0 @ Rot.from_rotvec(sol.x[:3]).as_matrix(), sol.x[3:6], float(np.median(np.abs(sol.fun))), len(pairs)


def smooth_self_cube_with_gyro(p_G_raw, R_G_raw, non_hold, hold_wins, t_imu, gyro, t_frames):
    """Exact self-contained smoothing of raw single-frame Kabsch self_cube poses on non-holdout segments."""
    n = len(p_G_raw)
    _, td, R_gi, bias, _ = ra.fit_gyro_and_bridge(R_G_raw, t_imu, gyro, t_frames, non_hold, hold_wins)
    dR_i = ra.integrate_gyro_steps(t_imu, gyro, t_frames + td * 1e-3, bias=bias)
    dR_g = np.einsum("ij,njk,lk->nil", R_gi, dR_i, R_gi)
    R_sm = R_G_raw.copy(); p_sm = p_G_raw.copy()
    hold_mask = np.zeros(n, dtype=bool)
    for a, b in hold_wins: hold_mask[a:b] = True
    edges = np.diff(np.concatenate([[0], (~hold_mask).astype(int), [0]]))
    starts = np.where(edges == 1)[0]; ends = np.where(edges == -1)[0]
    w_obs = (1.0 / np.radians(2.2)) ** 2; w_gyr = (1.0 / np.radians(0.08)) ** 2
    for s, e in zip(starts, ends):
        L = e - s
        if L < 5: continue
        nh_seg = non_hold[s:e]
        R_g_chain = np.zeros((L, 3, 3)); R_g_chain[0] = np.eye(3)
        for k in range(L - 1): R_g_chain[k + 1] = R_g_chain[k] @ dR_g[s + k]
        M = np.einsum("nij,nkj->ik", R_G_raw[s:e][nh_seg], R_g_chain[nh_seg])
        U, _, Vt = np.linalg.svd(M)
        R0 = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        R_cur = np.einsum("ij,njk->nik", R0, R_g_chain)
        for _ in range(6):
            H = np.zeros((3 * L, 3 * L)); g = np.zeros(3 * L)
            for k in range(L):
                if nh_seg[k]:
                    r = Rot.from_matrix(R_G_raw[s + k].T @ R_cur[k]).as_rotvec()
                    rn = np.linalg.norm(r)
                    wk = w_obs * (1.0 if rn < np.radians(4.0) else np.radians(4.0) / max(rn, 1e-9))
                    H[3*k:3*k+3, 3*k:3*k+3] += wk * np.eye(3); g[3*k:3*k+3] += wk * r
            for k in range(L - 1):
                dR = dR_g[s + k]
                r = Rot.from_matrix((R_cur[k] @ dR).T @ R_cur[k + 1]).as_rotvec()
                J0 = -dR.T
                H[3*k:3*k+3, 3*k:3*k+3] += w_gyr * np.eye(3)
                H[3*(k+1):3*(k+1)+3, 3*(k+1):3*(k+1)+3] += w_gyr * np.eye(3)
                H[3*k:3*k+3, 3*(k+1):3*(k+1)+3] += w_gyr * J0.T
                H[3*(k+1):3*(k+1)+3, 3*k:3*k+3] += w_gyr * J0
                g[3*k:3*k+3] += w_gyr * (J0.T @ r); g[3*(k+1):3*(k+1)+3] += w_gyr * r
            H[np.diag_indices_from(H)] += 1e-4
            dphi = np.linalg.solve(H, -g).reshape(L, 3)
            for k in range(L):
                R_cur[k] = R_cur[k] @ Rot.from_rotvec(np.clip(dphi[k], -0.2, 0.2)).as_matrix()
            if np.max(np.abs(dphi)) < 1e-5: break
        R_sm[s:e] = R_cur
        if L >= 7:
            for ax in range(3): p_sm[s:e, ax] = savgol_filter(p_G_raw[s:e, ax], window_length=7, polyorder=2)
    return p_sm, R_sm


def run_variant(head_spec, cube_src, solver_cfg, mode_tag, t_all, video_gray_cache):
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{mode_tag}__{head_spec}__{cube_src}"
    print(f"\n=====================================================================")
    print(f"  SELF-ANCHORED ROUTE F ({mode_tag}): head={head_spec}, cube={cube_src}")
    print(f"=====================================================================", flush=True)

    gAw_ref_all = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
    gBw_ref_all = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
    gAh_ref_all = np.stack(t_all["observation.gripper_A.pose_head"].to_numpy())
    gBh_ref_all = np.stack(t_all["observation.gripper_B.pose_head"].to_numpy())
    ps_all = np.stack(t_all["pose_source"].to_numpy())

    ep_data = {}
    for ep, cfg in ra.EP_CFG.items():
        off, n = cfg["off"], cfg["n"]
        hold = np.zeros(n, dtype=bool)
        for a, b in cfg["hold"]: hold[a:b] = True
        H_self = np.load(SELF_ROOT / "head_runs" / f"head_{ep}_{head_spec}.npz")["H_self"]
        if cube_src == "dataset_cube":
            Gh = {"A": gAh_ref_all[off:off+n], "B": gBh_ref_all[off:off+n]}
        elif cube_src == "self_cube_gyro":
            sc = np.load(SELF_CUBE_DIR / f"self_cube_{ep}.npz")
            Gh = {"A": sc["GAh_self"], "B": sc["GBh_self"]}
        else:
            raise ValueError(cube_src)
        pG_self, RG_self = {}, {}
        for g in ("A", "B"):
            pG_self[g], RG_self[g] = compose_gripper_world(H_self, Gh[g])
            if cube_src == "self_cube_gyro":
                t_frames = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")["t_rel_s"].to_numpy()
                imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[g]}.parquet")
                t_imu = imu["t_rel_s"].to_numpy()
                gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
                nh = (~hold) & (ps_all[off:off+n, 0 if g == "A" else 1] == 1)
                pG_self[g], RG_self[g] = smooth_self_cube_with_gyro(pG_self[g], RG_self[g], nh, cfg["hold"], t_imu, gyro, t_frames)
        ep_data[ep] = {
            "off": off, "n": n, "hold": hold, "H_self": H_self, "Gh": Gh,
            "pG_self": pG_self, "RG_self": RG_self,
            "ps": {"A": ps_all[off:off+n, 0] == 1, "B": ps_all[off:off+n, 1] == 1},
            "Gw_ref": {"A": gAw_ref_all[off:off+n], "B": gBw_ref_all[off:off+n]},
            "Gh_ref": {"A": gAh_ref_all[off:off+n], "B": gBh_ref_all[off:off+n]},
        }

    # 1. Self-anchored Sampson hand-eye T_gc on ep1 non-holdout frames ONLY
    Tgc_self, tgc_diag = {}, {}
    for grip in ("A", "B"):
        K, D = ra.load_calib_640(grip)
        nh = (~ep_data["ep1"]["hold"]) & ep_data["ep1"]["ps"][grip]
        R_gc, t_gc, med_px, n_pairs = calibrate_tgc_sampson_self(
            ep_data["ep1"]["pG_self"][grip], ep_data["ep1"]["RG_self"][grip],
            nh, video_gray_cache[("ep1", grip)], K, D, ra.MASK_X[grip])
        Tgc_self[grip] = (R_gc, t_gc)
        tgc_diag[grip] = {
            "t_gc_mm": np.round(t_gc * 1000.0, 2).tolist(),
            "t_gc_norm_mm": round(float(np.linalg.norm(t_gc) * 1000.0), 2),
            "sampson_med_px": round(med_px, 3), "n_pairs": int(n_pairs),
        }
        print(f"  [Self T_gc] ep1 {grip} ({n_pairs} pairs): t_gc={np.round(t_gc*1000,1)} mm, sampson={med_px:.2f} px", flush=True)

    # 2. Solve Route F strictly in W_self
    est_full = {}
    td_cam_ms = solver_cfg.get("td_cam_ms", 0.0)
    for ep, cfg in ra.EP_CFG.items():
        ed = ep_data[ep]; n, hold = ed["n"], ed["hold"]
        t_frames = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")["t_rel_s"].to_numpy()
        dt = float(np.median(np.diff(t_frames)))
        for grip in ("A", "B"):
            p_G_raw = ed["pG_self"][grip]; R_G_raw = ed["RG_self"][grip]
            non_hold = (~hold) & ed["ps"][grip]
            p_G_anc, R_G_anc = rfr.shift_nonhold_poses(p_G_raw, R_G_raw, t_frames, non_hold, td_cam_ms)
            K, D = ra.load_calib_640(grip)
            R_gc, t_gc = Tgc_self[grip]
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
            sgn, b_a, g_w, t_gi, acc_med = re1.fit_accel_lever_model(p_G_anc, R_G_anc, a_bar_g, B_bar_g, dt, non_hold, clip_flag)
            l_ic = t_gc - t_gi
            c_known = p_G_anc + np.einsum("nij,j->ni", R_G_anc, t_gc)
            frames = video_gray_cache[(ep, grip)]

            p_full_cam = p_G_anc.copy(); R_full_cam = R_G_anc.copy()
            p_full = p_G_raw.copy(); R_full = R_G_raw.copy()
            win_meta = []
            for a, b_end in cfg["hold"]:
                tw = time.time()
                ws, we = max(0, a - 120), min(n, b_end + 120)
                tr = rf.build_exact_orca_tracks_uv(
                    frames, ws, we, K, D, ra.MASK_X[grip], R_C_or,
                    gyro_klt_fixed=solver_cfg["gk"], dR_cam_gyro=dR_c_or)
                gw_use = rf.fit_local_flank_gravity(p_G_anc, R_G_anc, a_bar_g, B_bar_g, sgn, b_a, t_gi, dt, non_hold, clip_flag, ws, we) if solver_cfg["loc_g"] else g_w
                if gw_use is None: gw_use = g_w

                if solver_cfg["vggt"]:
                    pre = [f for f in range(max(0, a - 45), a, 5) if non_hold[f]]
                    if a - 1 not in pre and non_hold[a - 1]: pre.append(a - 1)
                    post = [f for f in range(b_end, min(n, b_end + 45), 5) if non_hold[f]]
                    if b_end not in post and non_hold[b_end]: post.insert(0, b_end)
                    mid = list(range(a, b_end, 3))
                    if b_end - 1 not in mid: mid.append(b_end - 1)
                    idx_all = pre + mid + post
                    is_anc_v = np.array([True]*len(pre) + [False]*len(mid) + [True]*len(post))
                    z = np.load(SELF_ROOT / "vggt_cache" / f"vggt_{ep}_{grip}_{a}_{b_end}.npz")
                    cv, _, _, vd = rd.align_vggt_with_gyro(
                        z["c_vggt"], z["R_cw_vggt"], R_Cv_or[idx_all],
                        c_known[np.array(idx_all)[is_anc_v]], is_anc_v, idx_all, a, b_end, c_known)
                    c_init = cv
                else:
                    cv, vd = None, None
                    tr5 = [[(o[0], o[4], o[5], o[3], None) for o in t] for t in tr]
                    c_init = re2.init_cpu_pnp_smooth(tr5, a, b_end, non_hold, c_known, R_C_or, K, D)

                c_opt, R_C_opt, n_pts, n_obs, med_px, dg, dbg = rfr.solve_route_f_kb_fixed(
                    tr, a, b_end, ws, we, non_hold, c_known, R_C_or, dR_c_or,
                    a_bar_g, B_bar_g, R_gc, sgn, b_a, gw_use, l_ic, dt, K, D,
                    c_init_150=c_init, c_vggt_150=cv, vggt_rot_dis_150=vd,
                    vggt_step_sigma_m=solver_cfg["vsig"], proj_mode=solver_cfg["proj"],
                    w_acc_imu=solver_cfg["w_acc"], huber_acc_mps2=solver_cfg["hub"],
                    use_rot_grav_jac=True, use_delta_bg=True,
                    cauchy_scale=solver_cfg["c_s"], progressive_stage0=solver_cfg["st0"],
                    w_dg_sigma=solver_cfg["wdg"], kb_tri_scale=solver_cfg.get("kb_ts", 0.65)
                )
                R_G_opt = np.einsum("nij,kj->nik", R_C_opt, R_gc)
                p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, t_gc)
                p_full_cam[a:b_end] = p_G_opt; R_full_cam[a:b_end] = R_G_opt
                p_ev, R_ev = rfr.shift_holdout_readout(p_full_cam, R_full_cam, t_frames, a, b_end, td_cam_ms)
                p_full[a:b_end] = p_ev; R_full[a:b_end] = R_ev
                win_meta.append({
                    "win": [a, b_end], "dt_s": round(time.time() - tw, 1),
                    "n_pts": int(n_pts), "n_obs": int(n_obs), "reproj_med_px": round(med_px, 2),
                })
            est_full[(ep, grip)] = (p_full, R_full, win_meta, acc_med, t_gi)
            print(f"  [Solved] {ep} {grip} | t_gi={np.round(t_gi*1000,1)} mm, acc_res={acc_med:.3f} m/s^2", flush=True)

    # 3. Score under all 4 protocols + exact algebraic floor decomposition
    res = {"tag": tag, "head_spec": head_spec, "cube_src": cube_src, "solver_cfg": solver_cfg,
           "tgc_self": tgc_diag, "episodes": {}, "summary": {}, "floor_decomposition": {}}
    save_trajs = {}
    arm_tot_f, arm_w_f, arm_h_f, arm_rss_f, arm_cos_f = [], [], [], [], []
    all_w_counts = {k: 0 for k in ["world_se3", "world_sim3", "in_head", "local_13s_se3"]}

    for ep, cfg in ra.EP_CFG.items():
        ed = ep_data[ep]; n, hold = ed["n"], ed["hold"]
        H_self = ed["H_self"]; pH_s = H_self[:, :3]; RH_s = Rot.from_quat(H_self[:, 3:7]).as_matrix()
        src_nh, dst_nh = [], []
        for g in ("A", "B"):
            nh = (~hold) & ed["ps"][g]
            src_nh.append(est_full[(ep, g)][0][nh])
            dst_nh.append(ed["Gw_ref"][g][nh, :3])
        _, R_se3, t_se3 = umeyama(np.vstack(src_nh), np.vstack(dst_nh), with_scale=False)
        s_sim3, R_sim3, t_sim3 = umeyama(np.vstack(src_nh), np.vstack(dst_nh), with_scale=True)

        ep_rec = {"global_sim3_scale": round(s_sim3, 4), "arms": {}}
        for g in ("A", "B"):
            p_full, R_full, win_meta, acc_med, t_gi = est_full[(ep, g)]
            save_trajs[f"{ep}_{g}_p_self"] = p_full; save_trajs[f"{ep}_{g}_R_self"] = R_full
            p_ref = ed["Gw_ref"][g][:, :3]; R_ref = Rot.from_quat(ed["Gw_ref"][g][:, 3:7]).as_matrix()
            ph_ref = ed["Gh_ref"][g][:, :3]; Rh_ref = Rot.from_quat(ed["Gh_ref"][g][:, 3:7]).as_matrix()
            nh = (~hold) & ed["ps"][g]

            # (1) Global SE(3)
            p_w_se3 = (p_full @ R_se3.T) + t_se3
            R_w_se3 = np.einsum("ij,njk->nik", R_se3, R_full)
            e_se3 = np.linalg.norm(p_w_se3 - p_ref, axis=1) * 1000.0
            r_se3 = rot_err_deg_vec(R_w_se3, R_ref)
            # (2) Global Sim(3)
            p_w_sim3 = s_sim3 * (p_full @ R_sim3.T) + t_sim3
            R_w_sim3 = np.einsum("ij,njk->nik", R_sim3, R_full)
            e_sim3 = np.linalg.norm(p_w_sim3 - p_ref, axis=1) * 1000.0
            r_sim3 = rot_err_deg_vec(R_w_sim3, R_ref)
            # (3) In-Head-Frame (ZERO alignment, ZERO Hw!)
            ph_est = np.einsum("nji,nj->ni", RH_s, p_full - pH_s)
            Rh_est = np.einsum("nji,njk->nik", RH_s, R_full)
            e_inh = np.linalg.norm(ph_est - ph_ref, axis=1) * 1000.0
            r_inh = rot_err_deg_vec(Rh_est, Rh_ref)

            # Exact algebraic floor decomposition on holdout: vec_tot = vec_w + vec_h
            p_oracle_self, _ = compose_gripper_world(H_self, ed["Gh_ref"][g])
            p_oracle_w = (p_oracle_self @ R_se3.T) + t_se3
            vec_tot = (p_w_se3 - p_ref) * 1000.0
            vec_w = (p_w_se3 - p_oracle_w) * 1000.0
            vec_h = (p_oracle_w - p_ref) * 1000.0
            assert np.max(np.abs((vec_w + vec_h) - vec_tot)) < 1e-6
            nw_h = np.linalg.norm(vec_w[hold], axis=1)
            nh_h = np.linalg.norm(vec_h[hold], axis=1)
            nt_h = np.linalg.norm(vec_tot[hold], axis=1)
            rms_w = float(np.sqrt(np.mean(nw_h**2))); rms_h = float(np.sqrt(np.mean(nh_h**2)))
            cos_h = float(np.mean((vec_w[hold] * vec_h[hold]).sum(1))) / max(rms_w * rms_h, 1e-9)
            arm_tot_f.append(float(np.mean(nt_h))); arm_w_f.append(float(np.mean(nw_h)))
            arm_h_f.append(float(np.mean(nh_h))); arm_rss_f.append(float(np.hypot(np.mean(nw_h), np.mean(nh_h))))
            arm_cos_f.append(cos_h)

            # (4) Local-13s-Flank SE(3)
            loc_e_list, loc_r_list, win_recs = [], [], []
            for wm in win_meta:
                a, b_end = wm["win"]
                ws, we = max(0, a - 120), min(n, b_end + 120)
                fl = np.zeros(n, dtype=bool); fl[ws:a] = True; fl[b_end:we] = True; fl &= nh
                _, R_loc, t_loc = umeyama(p_full[fl], p_ref[fl], with_scale=False)
                p_loc = (p_full[a:b_end] @ R_loc.T) + t_loc
                R_loc_all = np.einsum("ij,njk->nik", R_loc, R_full[a:b_end])
                e_loc = np.linalg.norm(p_loc - p_ref[a:b_end], axis=1) * 1000.0
                r_loc = rot_err_deg_vec(R_loc_all, R_ref[a:b_end])
                loc_e_list.append(e_loc); loc_r_list.append(r_loc)
                wr = {
                    **wm,
                    "world_se3": stat_dict(e_se3[a:b_end], r_se3[a:b_end]),
                    "world_sim3": stat_dict(e_sim3[a:b_end], r_sim3[a:b_end]),
                    "in_head": stat_dict(e_inh[a:b_end], r_inh[a:b_end]),
                    "local_13s_se3": stat_dict(e_loc, r_loc),
                }
                for mk in all_w_counts:
                    if wr[mk]["mean_mm"] < 20.0:
                        all_w_counts[mk] += 1
                win_recs.append(wr)

            sp = np.linalg.norm(np.diff(p_full, axis=0), axis=1) * 30.0
            arm_rec = {
                "world_se3_holdout": stat_dict(e_se3[hold], r_se3[hold]),
                "world_se3_nonhold_cube": stat_dict(e_se3[nh], r_se3[nh]),
                "world_sim3_holdout": stat_dict(e_sim3[hold], r_sim3[hold]),
                "in_head_holdout": stat_dict(e_inh[hold], r_inh[hold]),
                "in_head_nonhold_cube": stat_dict(e_inh[nh], r_inh[nh]),
                "local_13s_se3_holdout": stat_dict(np.concatenate(loc_e_list), np.concatenate(loc_r_list)),
                "head_oracle_floor_mm": round(float(np.mean(nh_h)), 2),
                "teleports_gt_3mps": int((sp > 3.0).sum()),
                "peak_speed_mps": round(float(sp.max()), 3),
                "t_gi_mm": np.round(t_gi * 1000.0, 2).tolist(),
                "acc_resid_mps2": round(float(acc_med), 3),
                "windows": win_recs,
            }
            ep_rec["arms"][g] = arm_rec
            print(f"  >>> {ep} {g} | W-SE3={arm_rec['world_se3_holdout']['mean_mm']:5.1f} (floor={arm_rec['head_oracle_floor_mm']:4.1f}) "
                  f"| W-Sim3={arm_rec['world_sim3_holdout']['mean_mm']:5.1f} "
                  f"| In-Head={arm_rec['in_head_holdout']['mean_mm']:5.1f} "
                  f"| Loc13s={arm_rec['local_13s_se3_holdout']['mean_mm']:5.1f} mm | tele={arm_rec['teleports_gt_3mps']}", flush=True)
        res["episodes"][ep] = ep_rec

    weights = [600, 600, 300, 300]
    for mk, wk in [("world_se3_holdout", "world_se3"), ("world_sim3_holdout", "world_sim3"),
                   ("in_head_holdout", "in_head"), ("local_13s_se3_holdout", "local_13s_se3")]:
        av = [res["episodes"][ep]["arms"][g][mk]["mean_mm"] for ep in ("ep1", "ep2") for g in ("A", "B")]
        am = [res["episodes"][ep]["arms"][g][mk]["med_mm"] for ep in ("ep1", "ep2") for g in ("A", "B")]
        ar = [res["episodes"][ep]["arms"][g][mk]["rms_mm"] for ep in ("ep1", "ep2") for g in ("A", "B")]
        res["summary"][mk] = {
            "per_arm_mm": [round(v, 2) for v in av],
            "four_arm_mean_mm": round(float(np.mean(av)), 2),
            "four_arm_med_mm": round(float(np.mean(am)), 2),
            "four_arm_rms_mm": round(float(np.mean(ar)), 2),
            "pooled_1800fr_mean_mm": round(sum(v * w for v, w in zip(av, weights)) / sum(weights), 2),
            "wins_lt_20": all_w_counts[wk],
        }
    res["floor_decomposition"] = {
        "total_world_se3_mm": round(float(np.mean(arm_tot_f)), 2),
        "wrist_in_head_mm": round(float(np.mean(arm_w_f)), 2),
        "head_oracle_floor_mm": round(float(np.mean(arm_h_f)), 2),
        "rss_approx_mm": round(float(np.mean(arm_rss_f)), 2),
        "mean_corr_cos": round(float(np.mean(arm_cos_f)), 3),
    }

    print(f"\n  ================ SUMMARY ({tag}) ================")
    for mk, sv in res["summary"].items():
        print(f"  {mk:24s}: 4-arm={sv['four_arm_mean_mm']:5.2f} mm {sv['per_arm_mm']} | pooled={sv['pooled_1800fr_mean_mm']:5.2f} | <20: {sv['wins_lt_20']}/12")
    fd = res["floor_decomposition"]
    print(f"  Floor decomp: Total={fd['total_world_se3_mm']:.2f} = Wrist({fd['wrist_in_head_mm']:.2f}) (+) HeadOracle({fd['head_oracle_floor_mm']:.2f}), RSS={fd['rss_approx_mm']:.2f}, cos={fd['mean_corr_cos']:+.3f}")

    json.dump(res, open(OUT / f"{tag}.json", "w"), indent=2)
    np.savez_compressed(OUT / f"trajs_{tag}.npz", **save_trajs)
    print(f"  Saved {OUT / f'{tag}.json'}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hyb", "cpu"], default="hyb")
    ap.add_argument("--tag", default="route_f_plus")
    ap.add_argument("--variants", default="1920_global_ba:dataset_cube,1920_global_ba:self_cube_gyro,640_global_ba:dataset_cube")
    ap.add_argument("--proj", default="pinhole")
    ap.add_argument("--loc-g", action="store_true")
    ap.add_argument("--no-gk", action="store_true")
    ap.add_argument("--w-acc", type=float, default=500.0)
    ap.add_argument("--hub", type=float, default=2.0)
    ap.add_argument("--vsig", type=float, default=0.035)
    ap.add_argument("--wdg", type=float, default=1.0)
    ap.add_argument("--c-s", type=float, default=1.0)
    ap.add_argument("--st0", action="store_true")
    ap.add_argument("--td-cam-ms", type=float, default=0.0)
    args = ap.parse_args()

    solver_cfg = dict(
        vggt=(args.mode == "hyb"), proj=args.proj, loc_g=args.loc_g, gk=(not args.no_gk),
        w_acc=args.w_acc, hub=args.hub, vsig=(args.vsig if args.mode == "hyb" else 0.0),
        wdg=args.wdg, c_s=args.c_s, st0=args.st0, td_cam_ms=args.td_cam_ms,
    )
    t_all = pq.read_table(ra.PARQUET)
    video_gray_cache = {}
    for ep, cfg in ra.EP_CFG.items():
        for grip in ("A", "B"):
            video_gray_cache[(ep, grip)] = ra.load_video_gray(grip, cfg["off"], cfg["n"])
    for item in [x.strip() for x in args.variants.split(",") if x.strip()]:
        head_spec, cube_src = item.split(":")
        run_variant(head_spec, cube_src, solver_cfg, args.tag, t_all, video_gray_cache)


if __name__ == "__main__":
    main()
