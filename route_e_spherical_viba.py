#!/usr/bin/env python3
"""Route E: Pure-CPU Spherical Visual-Inertial Schur Bundle Adjustment
(ZERO GPU, ZERO VGGT-1B, ZERO neural network, 100% Zero-Leakage Protocol).

Key literature-grounded upgrades over Orca Route C-v1 (24.8 mm CPU) & Route D+ (18.6 mm GPU):
  1. Tangent-Space Spherical Bearing BA (Kannala & Brandt 2006; Luo et al. 2026 arXiv:2611.11934v1):
     Eliminates ~8.5x sec^2(theta) peripheral distortion of pinhole residuals on wide-FOV fisheye lenses
     and unlocks wide-angle rays down to ray[2] > 0.08 (theta < 85.4 deg).
  2. Forster-Style Exact Triangular-Kernel IMU Preintegration + IMU Lever Arm t_gi (Forster et al. 2016/2017;
     Yang et al. RSS 2020 / arXiv:2201.09170v3):
     Models the ~62-66 mm physical accelerometer-to-cube offset t_gi (l_ic = t_gc - t_gi), pulls R_G(t_k)
     outside the 300 Hz integral for exact rotation-coupled gravity Jacobians in 6-DoF BA, adds both world
     gravity offset delta_g(3) and body-frame accel bias offset delta_ba(3), and uses Huber weighting against
     4g impact clipping / IMU packet gaps.
  3. Exact Endpoint-Bias-Consistent SO(3) Gyro Integration:
     Solves for per-window constant body-frame gyro bias shift db_g_win hitting R_G[b_end] exactly, so
     Stage-3 6-DoF gyro factors are 100% consistent with boundary poses (fixing ep1_B 7.6 deg unbridged tug).
  4. Gyro-Predicted KLT (Yang et al. 2026 PMC13611355) + Dynamic ArUco Masking of Other Gripper +
     Known-Rotation 2-Point RANSAC SIFT Revisit Matching:
     Tracks cleanly through fast 8 deg/frame rotations and rejects dynamic occluder tracks (other cube/hand).
  5. Pure-CPU Convex Global Translation Averaging + Anchor-PnP + Lever-Arm IMU Initialization
     (inspired by GLOMAP, Pan et al. ECCV 2024):
     Eliminates Route C-v1's straight-line initialization collapse without needing VGGT-1B or a GPU!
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
from scipy.spatial.transform import Rotation as Rot, Slerp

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
import route_a_wrist_map_pnp as ra
import route_c_local_gyro_ba as rc


def skew_mat(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)


def make_tangent_basis(rays):
    """For unit rays u (N, 3), return orthonormal tangent basis B = [b1, b2] (N, 2, 3)."""
    ref = np.zeros_like(rays)
    use_x = np.abs(rays[:, 0]) < 0.8
    ref[use_x, 0] = 1.0
    ref[~use_x, 1] = 1.0
    b1 = np.cross(rays, ref)
    b1 /= np.maximum(np.linalg.norm(b1, axis=1, keepdims=True), 1e-12)
    b2 = np.cross(rays, b1)
    b2 /= np.maximum(np.linalg.norm(b2, axis=1, keepdims=True), 1e-12)
    return np.stack([b1, b2], axis=1)


def rot_angle_deg(R1, R2):
    dR = R1.swapaxes(-1, -2) @ R2
    tr = np.clip((dR[..., 0, 0] + dR[..., 1, 1] + dR[..., 2, 2] - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(tr))


def fit_gyro_robust_and_endpoint_bias(R_G, t_imu, gyro, t_frames, non_hold, hold_windows, mode="endpoint_bias"):
    """Fit (td, R_gi, b_g_ep) strictly on non-holdout frames (~hold & ps==1).
    Then for each holdout window [a, b_end):
      - mode=='endpoint_bias': solve for constant body-frame gyro bias shift db_win so integrating 300 Hz gyro
        with b_win = b_g_ep + db_win hits R_G[b_end] exactly; returns both R_G_est and per-step dR_g_steps!
      - mode=='orca_gyro': replicate Orca's tangent-space bridge + global-bias dR_g_steps.
    """
    R_G_orca, td, R_gi, b_ep, med_g = ra.fit_gyro_and_bridge(R_G, t_imu, gyro, t_frames, non_hold, hold_windows)
    dR_i_ep = ra.integrate_gyro_steps(t_imu, gyro, t_frames + td * 1e-3, bias=b_ep)
    dR_g_steps = np.einsum("ij,njk,lk->nil", R_gi, dR_i_ep, R_gi)
    if mode == "orca_gyro":
        return R_G_orca, dR_g_steps, td, R_gi, b_ep, med_g

    R_est = R_G.copy()
    tf = t_frames + td * 1e-3
    for (a, b_end) in hold_windows:
        # Solve 3-DoF constant local gyro bias db_win in IMU frame so forward integration a-1 -> b_end hits R_G[b_end]
        tf_w = tf[a - 1:b_end + 1]
        T_w = float(tf_w[-1] - tf_w[0])
        db = np.zeros(3, dtype=np.float64)
        for _ in range(4):
            dR_iw = ra.integrate_gyro_steps(t_imu, gyro, tf_w, bias=b_ep + db)
            dR_gw = np.einsum("ij,njk,lk->nil", R_gi, dR_iw, R_gi)
            Rw = np.zeros((len(tf_w), 3, 3))
            Rw[0] = R_G[a - 1]
            for k in range(len(dR_gw)):
                Rw[k + 1] = Rw[k] @ dR_gw[k]
            # Endpoint residual in final gripper frame: Rw[-1]^T R_G[b_end] ≈ exp(r_end)
            # If we increase db, gyro rate decreases, so Rw rotates by -R_gi @ db * dt at each step.
            # Exact Jacobian via adjoint accumulation: sum_k (R_{k->end}^T R_gi dt_k)
            r_end = Rot.from_matrix(Rw[-1].T @ R_G[b_end]).as_rotvec()
            if np.linalg.norm(r_end) < 1e-7:
                break
            J_db = np.zeros((3, 3))
            R_to_end = np.eye(3)
            for k in range(len(dR_gw) - 1, -1, -1):
                dt_k = tf_w[k + 1] - tf_w[k]
                # dR_gw[k] = R_gi exp((w - b - db) dt_k) R_gi^T; perturbation moves Rw[-1] by -R_to_end^T R_gi db dt_k
                J_db -= R_to_end.T @ R_gi * dt_k
                R_to_end = dR_gw[k] @ R_to_end
            # Want r_end + (-J_db) * ddb = 0 => J_db * ddb = r_end (since r_end = log(Rw_end^T R_gt), changing Rw_end by exp(J_db ddb) reduces r_end by J_db ddb!)
            ddb = np.linalg.solve(J_db, r_end)
            db = db + ddb
        # Final integration with converged b_ep + db
        dR_iw = ra.integrate_gyro_steps(t_imu, gyro, tf_w, bias=b_ep + db)
        dR_gw = np.einsum("ij,njk,lk->nil", R_gi, dR_iw, R_gi)
        Rw = np.zeros((len(tf_w), 3, 3))
        Rw[0] = R_G[a - 1]
        for k in range(len(dR_gw)):
            Rw[k + 1] = Rw[k] @ dR_gw[k]
        R_est[a:b_end] = Rw[1:-1]
        dR_g_steps[a - 1:b_end] = dR_gw
    return R_est, dR_g_steps, td, R_gi, b_ep, med_g


def preintegrate_accel_body_triangular(t_imu, gyro, acc, t_frames, td_ms, b_g, R_gi):
    """Forster-style body-frame triangular-kernel preintegration at each frame k=1..n-2.
    Pulls R_G(t_k) OUTSIDE the integral so:
      a_tri^w[k] = R_G(t_k) @ (sgn * a_bar_g[k] - B_bar_g[k] @ b_a) + g_w
    Completely independent of pose trajectory R_G(t_k)! Uses ONLY 300 Hz IMU!
    Returns (a_bar_g [n,3], B_bar_g [n,3,3], dt, acc_clip_flag [n])."""
    tf = t_frames + td_ms * 1e-3
    n = len(tf)
    dt = float(np.median(np.diff(tf)))
    idx_f = np.searchsorted(t_imu, tf)
    a_bar_g = np.zeros((n, 3), dtype=np.float64)
    B_bar_g = np.zeros((n, 3, 3), dtype=np.float64)
    clip_flag = np.zeros(n, dtype=bool)

    for k in range(1, n - 1):
        t_prev, t_curr, t_next = tf[k - 1], tf[k], tf[k + 1]
        dt1, dt2_k = t_curr - t_prev, t_next - t_curr
        i0 = max(0, idx_f[k - 1] - 1)
        i1 = min(len(t_imu) - 1, idx_f[k + 1] + 1)
        # First integrate relative orientation from t_prev to t_next, recording R_rel at t_curr
        seg_data = []
        R_cur = np.eye(3)
        R_at_curr = np.eye(3)
        passed_curr = False
        max_a = 0.0
        for i in range(i0, i1):
            ta = max(t_imu[i], t_prev)
            tb = min(t_imu[i + 1], t_next)
            if tb <= ta:
                continue
            # Split at t_curr if straddling t_curr for exact R_at_curr!
            sub_segs = [(ta, t_curr), (t_curr, tb)] if (ta < t_curr < tb) else [(ta, tb)]
            dt_seg = max(t_imu[i + 1] - t_imu[i], 1e-9)
            for sa, sb in sub_segs:
                dts = sb - sa
                if dts <= 0:
                    continue
                tm = 0.5 * (sa + sb)
                alpha = (tm - t_imu[i]) / dt_seg
                wm = (1.0 - alpha) * gyro[i] + alpha * gyro[i + 1] - b_g
                am = (1.0 - alpha) * acc[i] + alpha * acc[i + 1]
                max_a = max(max_a, float(np.max(np.abs(am))))
                R_mid = R_cur @ Rot.from_rotvec(0.5 * wm * dts).as_matrix()
                wt = ((tm - t_prev) / dt1 * dts / dt1) if tm <= t_curr else ((t_next - tm) / dt2_k * dts / dt2_k)
                seg_data.append((wt, R_mid, am))
                R_cur = R_cur @ Rot.from_rotvec(wm * dts).as_matrix()
                if not passed_curr and sb >= t_curr - 1e-12:
                    R_at_curr = R_cur.copy()
                    passed_curr = True
        if not seg_data:
            continue
        # Shift frame so relative rotation at t_curr is Identity: dR_i(tau) = R_at_curr^T @ R_mid(tau)
        # Then in gripper frame at t_curr: dR_g(tau) @ R_gi = R_gi @ dR_i(tau)!
        R_at_curr_T = R_at_curr.T
        a_int = np.zeros(3)
        B_int = np.zeros((3, 3))
        w_sum = 0.0
        for wt, R_mid, am in seg_data:
            dRi = R_at_curr_T @ R_mid
            M = R_gi @ dRi  # gripper frame at t_curr <- IMU frame at tau
            a_int += wt * (M @ am)
            B_int += wt * M
            w_sum += wt
        if w_sum > 0:
            a_bar_g[k] = a_int / w_sum
            B_bar_g[k] = B_int / w_sum
        if max_a > 38.5:  # near 4g = 39.22 m/s^2 saturation
            clip_flag[k] = True
    return a_bar_g, B_bar_g, dt, clip_flag


def fit_accel_lever_model(p_G, R_G, a_bar_g, B_bar_g, dt, non_hold, clip_flag):
    """Calibrate (sgn, b_a, g_w, t_gi) strictly on non-holdout frames (~hold & ps==1) using Huber least squares.
    Model: a_G[k] = sgn * R_G[k] a_bar_g[k] - R_G[k] B_bar_g[k] b_a + g_w - ddR_G[k] t_gi."""
    n = len(p_G)
    a_gt = np.zeros((n, 3))
    a_gt[1:-1] = (p_G[2:] - 2.0 * p_G[1:-1] + p_G[:-2]) / (dt * dt)
    ddR_G = np.zeros((n, 3, 3))
    ddR_G[1:-1] = (R_G[2:] - 2.0 * R_G[1:-1] + R_G[:-2]) / (dt * dt)
    nh_in = np.where(non_hold[1:-1] & non_hold[:-2] & non_hold[2:] & (~clip_flag[1:-1]))[0] + 1

    a_rot = np.einsum("nij,nj->ni", R_G, a_bar_g)
    B_rot = np.einsum("nij,njk->nik", R_G, B_bar_g)
    M = len(nh_in)
    best = None
    for sgn in (+1.0, -1.0):
        A = np.zeros((3 * M, 9), dtype=np.float64)
        y = np.zeros(3 * M, dtype=np.float64)
        for im, k in enumerate(nh_in):
            A[3*im:3*im+3, 0:3] = -B_rot[k]
            A[3*im:3*im+3, 3:6] = np.eye(3)
            A[3*im:3*im+3, 6:9] = -ddR_G[k]
            y[3*im:3*im+3] = a_gt[k] - sgn * a_rot[k]
        sol = least_squares(lambda x: A @ x - y, np.zeros(9), loss="huber", f_scale=0.5).x
        pred = sgn * a_rot[nh_in] - np.einsum("nij,j->ni", B_rot[nh_in], sol[:3]) + sol[3:6] - np.einsum("nij,j->ni", ddR_G[nh_in], sol[6:9])
        med = float(np.median(np.linalg.norm(pred - a_gt[nh_in], axis=1)))
        if best is None or med < best[0]:
            best = (med, sgn, sol[:3], sol[3:6], sol[6:9])
    med_a, sgn, b_a, g_w, t_gi = best
    return sgn, b_a, g_w, t_gi, med_a


def ransac_2pt_known_rot(u1, u2, R21, f_avg, n_iter=150, thresh_px=2.5, rng=None):
    """Known-rotation 2-point RANSAC for translation direction t21 (unit vector, R2^T (c1 - c2) / ||...||).
    Exact on unit sphere S^2! Rejects dynamic objects whose relative rotation disagrees with R21.
    Returns (inlier_mask, t21_unit, med_parallax_deg) or (None, None, 0.0)."""
    m = len(u1)
    if m < 10:
        return None, None, 0.0
    if rng is None:
        rng = np.random.default_rng(0)
    # Rotate u1 into cam2 frame: v1 = R21 @ u1
    v1 = u1 @ R21.T
    # Cross products n_i = u2_i x v1_i; epipolar constraint is t21^T n_i = 0!
    cross = np.cross(u2, v1)  # (m, 3)
    cross_norm = np.linalg.norm(cross, axis=1)
    # Angular flow magnitude (parallax indicator after rotation compensation!)
    ang_flow_deg = np.degrees(np.arcsin(np.clip(cross_norm, 0.0, 1.0)))
    if np.percentile(ang_flow_deg, 75) < 0.8:
        # Pure rotation / zero translation: still accept correspondences with small flow as valid tracks,
        # but don't produce a noisy translation direction!
        inl_pure = ang_flow_deg * (np.pi / 180.0) * f_avg < thresh_px * 1.5
        return inl_pure, None, float(np.median(ang_flow_deg))

    # Sample pairs with non-trivial flow
    good_pool = np.where(ang_flow_deg > 0.5)[0]
    if len(good_pool) < 6:
        good_pool = np.arange(m)
    best_cnt = 0
    best_t = None
    best_inl = None
    thresh_rad = thresh_px / f_avg
    n_try = min(n_iter, max(20, len(good_pool) * (len(good_pool) - 1) // 2))
    idx_pairs = rng.integers(0, len(good_pool), size=(n_try, 2))

    for p0, p1 in idx_pairs:
        if p0 == p1:
            continue
        i0, i1 = good_pool[p0], good_pool[p1]
        t_cand = np.cross(cross[i0], cross[i1])
        tn = np.linalg.norm(t_cand)
        if tn < 1e-8:
            continue
        t_cand /= tn
        # Angular epipolar error on S^2: |u2^T (t x v1)| / ||t x v1|| = |t^T (u2 x v1)| / ||t x v1||
        txv1 = np.cross(t_cand[None, :], v1)
        den = np.maximum(np.linalg.norm(txv1, axis=1), 1e-8)
        err = np.abs(cross @ t_cand) / den
        inl = err < thresh_rad
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_t = t_cand
            best_inl = inl

    if best_t is None or best_cnt < 10:
        return None, None, 0.0

    # Refine t21 via SVD on inlier cross vectors (weighted by 1/||t x v1||)
    for _ in range(2):
        txv1 = np.cross(best_t[None, :], v1[best_inl])
        w = 1.0 / np.maximum(np.linalg.norm(txv1, axis=1), 0.05)
        A = cross[best_inl] * w[:, None]
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
        best_t = Vt[-1]
        txv1_all = np.cross(best_t[None, :], v1)
        err = np.abs(cross @ best_t) / np.maximum(np.linalg.norm(txv1_all, axis=1), 1e-8)
        best_inl = err < thresh_rad

    # Cheirality check to disambiguate +t21 vs -t21:
    # Model: lam2 * u2 = lam1 * v1 + t21  (where t21 = R2^T (c1 - c2), vector from cam2 to cam1 in cam2 frame)
    # Cross with u2: 0 = lam1 (u2 x v1) + (u2 x t21) => lam1 = -(u2 x t21) . (u2 x v1) / ||u2 x v1||^2
    # Cross with v1: lam2 (v1 x u2) = v1 x t21 => lam2 = (v1 x t21) . (v1 x u2) / ||v1 x u2||^2
    u2_in = u2[best_inl]; v1_in = v1[best_inl]; c_in = cross[best_inl]
    c_n2 = np.maximum((c_in * c_in).sum(1), 1e-10)
    lam1 = -(np.cross(u2_in, best_t[None, :]) * c_in).sum(1) / c_n2
    lam2 = -(np.cross(v1_in, best_t[None, :]) * c_in).sum(1) / c_n2
    pos = (lam1 > 0) & (lam2 > 0)
    neg = (lam1 < 0) & (lam2 < 0)
    if neg.sum() > pos.sum():
        best_t = -best_t
        lam1, lam2 = -lam1, -lam2
        pos = (lam1 > 0) & (lam2 > 0)
    # Keep only cheirally valid inliers (positive depth in both views!)
    final_inl = np.zeros(m, dtype=bool)
    inl_idx = np.where(best_inl)[0]
    final_inl[inl_idx[pos]] = True
    if final_inl.sum() < 10:
        return None, None, 0.0
    return final_inl, best_t, float(np.median(ang_flow_deg[final_inl]))


def build_local_tracks_and_rel_dirs(frames, win_start, win_end, K, D, mask_x, R_C_prior, dR_cam_gyro,
                                    klt_mode="gyro_aruco"):
    """Build dense 30 fps KLT tracks + known-rotation 2-pt RANSAC SIFT revisit tracks + relative translation
    directions for convex global translation averaging!
    Returns (tracks, rel_dirs) where each track is list of (fi, ray, B_2x3) and rel_dirs is list of (f1, f2, t_w_12, weight)."""
    f_avg = 0.5 * (K[0, 0] + K[1, 1])
    base_mask = np.zeros((400, 640), dtype=np.uint8)
    base_mask[6:394, 6:mask_x] = 255

    # Dynamic ArUco masking of the OTHER gripper's cube
    masks = {}
    if klt_mode == "gyro_aruco":
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        aruco_det = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        for fi in range(win_start, win_end):
            m = base_mask.copy()
            corners, _, _ = aruco_det.detectMarkers(frames[fi])
            if corners:
                for c in corners:
                    pts = c[0]
                    cx_m, cy_m = pts.mean(0)
                    rad = int(max(np.linalg.norm(pts - [cx_m, cy_m], axis=1)) * 2.5) + 12
                    cv2.circle(m, (int(cx_m), int(cy_m)), rad, 0, -1)
            masks[fi] = m
    else:
        for fi in range(win_start, win_end):
            masks[fi] = base_mask

    # --- 1. Continuous 30 fps Forward-Backward KLT (gyro-predicted if gyro_aruco) ---
    klt_params = dict(winSize=(21, 21), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    klt_init = dict(**klt_params, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    active = {}
    finished = []
    next_tid = 0
    max_n = 320 if klt_mode == "gyro_aruco" else 280
    min_dist = 9 if klt_mode == "gyro_aruco" else 10

    for fi in range(win_start, win_end):
        im = frames[fi]
        if fi > win_start and len(active) > 0:
            tids = list(active.keys())
            p0 = np.array([active[t][-1][1:] for t in tids], dtype=np.float32)
            if klt_mode == "gyro_aruco":
                rays0 = ra.undistort_kb_rays(p0.astype(np.float64), K, D)
                rays1_pred = rays0 @ dR_cam_gyro[fi - 1]
                ok_p = rays1_pred[:, 2] > 0.05
                p1_init = p0.copy()
                if ok_p.any():
                    p1_init[ok_p] = ra.project_kb(rays1_pred[ok_p], K, D).astype(np.float32)
                p1, st1, _ = cv2.calcOpticalFlowPyrLK(frames[fi - 1], im, p0.reshape(-1, 1, 2), p1_init.reshape(-1, 1, 2), **klt_init)
                p0r, st2, _ = cv2.calcOpticalFlowPyrLK(im, frames[fi - 1], p1, p0.reshape(-1, 1, 2).copy(), **klt_init)
            else:
                p1, st1, _ = cv2.calcOpticalFlowPyrLK(frames[fi - 1], im, p0.reshape(-1, 1, 2), None, **klt_params)
                p0r, st2, _ = cv2.calcOpticalFlowPyrLK(im, frames[fi - 1], p1, None, **klt_params)
            fb = np.linalg.norm((p0 - p0r.reshape(-1, 2)), axis=1)
            p1_2d = p1.reshape(-1, 2)
            new_active = {}
            m_cur = masks[fi]
            for tid, pt, s1, s2, e_fb in zip(tids, p1_2d, st1.ravel(), st2.ravel(), fb):
                u, v = float(pt[0]), float(pt[1])
                ui, vi = int(round(u)), int(round(v))
                if s1 == 1 and s2 == 1 and e_fb < 0.7 and 4 <= ui < mask_x - 2 and 4 <= vi < 396 and m_cur[vi, ui] > 0:
                    active[tid].append((fi, u, v))
                    new_active[tid] = active[tid]
                else:
                    if len(active[tid]) >= 5:
                        finished.append(active[tid])
            active = new_active

        if (fi - win_start) % 3 == 0 or len(active) < 140:
            m = masks[fi].copy()
            for tr in active.values():
                u, v = tr[-1][1:]
                cv2.circle(m, (int(round(u)), int(round(v))), min_dist, 0, -1)
            need = max_n - len(active)
            if need > 10:
                cs = cv2.goodFeaturesToTrack(im, maxCorners=need, qualityLevel=0.01,
                                             minDistance=min_dist, mask=m, blockSize=5)
                if cs is not None:
                    for u, v in cs.reshape(-1, 2):
                        active[next_tid] = [(fi, float(u), float(v))]
                        next_tid += 1
    for tr in active.values():
        if len(tr) >= 5:
            finished.append(tr)

    min_ray_z = 0.08 if klt_mode == "gyro_aruco" else 0.28
    tracks = []
    for tr in finished:
        if len(tr) > 12:
            sub = tr[::2]
            if sub[-1][0] != tr[-1][0]:
                sub.append(tr[-1])
        else:
            sub = tr
        pts = np.array([[u, v] for _, u, v in sub], dtype=np.float64)
        rays = ra.undistort_kb_rays(pts, K, D)
        ok = rays[:, 2] > min_ray_z
        if ok.sum() < 4:
            continue
        rays_ok = rays[ok]
        B_ok = make_tangent_basis(rays_ok)
        fids_ok = [sub[i][0] for i in range(len(sub)) if ok[i]]
        obs = [(fids_ok[j], rays_ok[j], B_ok[j]) for j in range(len(fids_ok))]
        tracks.append(obs)

    # --- 2. Dense SIFT Revisit Tracks + Known-Rotation 2-Point RANSAC ---
    sift = cv2.SIFT_create(nfeatures=1000)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    stride = 4 if klt_mode == "gyro_aruco" else 5
    kf_idx = list(range(win_start, win_end, stride))
    feats = {}
    for fi in kf_idx:
        kps, desc = sift.detectAndCompute(frames[fi], masks[fi])
        if desc is not None and len(kps) >= 20:
            pts = np.array([kp.pt for kp in kps], dtype=np.float64)
            rays = ra.undistort_kb_rays(pts, K, D)
            feats[fi] = (rays, desc)

    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    kfv = [fi for fi in kf_idx if fi in feats]
    nk = len(kfv)
    R_kf = np.array([R_C_prior[fi] for fi in kfv])
    rng = np.random.default_rng(42)
    rel_dirs = []  # (f1, f2, t_w_dir_1_minus_2, weight)

    for i in range(nk):
        dR = R_kf[i].T @ R_kf
        angs = np.degrees(np.arccos(np.clip((dR[:, 0, 0] + dR[:, 1, 1] + dR[:, 2, 2] - 1.0) * 0.5, -1.0, 1.0)))
        cands = set()
        for s in (1, 2, 4, 8):
            if i + s < nk:
                cands.add(i + s)
        rev = [j for j in range(i + 10, nk) if angs[j] < 50.0]
        if len(rev) > 12:
            rev = [rev[k] for k in np.linspace(0, len(rev) - 1, 12).astype(int)]
        cands.update(rev)
        f1 = kfv[i]
        r1, d1 = feats[f1]
        for j in sorted(cands):
            f2 = kfv[j]
            r2, d2 = feats[f2]
            ms = bf.knnMatch(d1, d2, k=2)
            good = [m for m, nn in ms if m.distance < 0.74 * nn.distance
                    and r1[m.queryIdx, 2] > min_ray_z and r2[m.trainIdx, 2] > min_ray_z]
            if len(good) < 12:
                continue
            u1 = r1[[m.queryIdx for m in good]]
            u2 = r2[[m.trainIdx for m in good]]
            R21 = R_C_prior[f2].T @ R_C_prior[f1]
            if klt_mode == "gyro_aruco":
                inl, t21, med_par = ransac_2pt_known_rot(u1, u2, R21, f_avg, n_iter=150, thresh_px=2.8, rng=rng)
                if inl is None or int(inl.sum()) < 12:
                    continue
                for m, ok in zip(good, inl):
                    if ok:
                        union((f1, m.queryIdx), (f2, m.trainIdx))
                if t21 is not None and med_par >= 1.5 and int(inl.sum()) >= 16:
                    # t21 = R2^T (c1 - c2) / ||c1 - c2||  =>  t_w = R2 @ t21 points from c2 to c1!
                    t_w = R_C_prior[f2] @ t21
                    wt = min(int(inl.sum()), 60) / 30.0 * min(med_par / 3.0, 2.0)
                    rel_dirs.append((f1, f2, t_w, wt))
            else:
                p1 = u1[:, :2] / u1[:, 2:3]
                p2 = u2[:, :2] / u2[:, 2:3]
                try:
                    E, inl = cv2.findEssentialMat(p1, p2, np.eye(3), cv2.RANSAC, 0.999, 0.005)
                except cv2.error:
                    continue
                if E is None or inl is None or int(inl.sum()) < 12:
                    continue
                for m, ok in zip(good, inl.ravel().astype(bool)):
                    if ok:
                        union((f1, m.queryIdx), (f2, m.trainIdx))

    sift_groups = {}
    for node in list(parent.keys()):
        sift_groups.setdefault(find(node), []).append(node)
    for nodes in sift_groups.values():
        by_f = {}
        for fi, ki in nodes:
            if fi not in by_f:
                by_f[fi] = ki
        if len(by_f) < 3:
            continue
        fids = sorted(by_f.keys())
        rays_ok = np.array([feats[fi][0][by_f[fi]] for fi in fids], dtype=np.float64)
        B_ok = make_tangent_basis(rays_ok)
        obs = [(fids[j], rays_ok[j], B_ok[j]) for j in range(len(fids))]
        tracks.append(obs)

    return tracks, rel_dirs


def convex_init_gta_pnp_imu(tracks, rel_dirs, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior,
                            a_bar_g, B_bar_g, R_G_prior, R_gc, sgn, b_a, g_w, l_ic, dt, f_avg,
                            init_mode="convex_gta_imu"):
    """Pure-CPU trajectory initializer combining:
      1. Anchor-triangulated 3D map -> 2-pt known-rotation PnP RANSAC (spherical residual)
      2. Known-rotation global relative translation directions (I - t_w t_w^T)(c_1 - c_2) = 0 with Huber IRLS
      3. Lever-arm 300 Hz accelerometer 2nd-difference constraints + free (delta_g, delta_ba)
    Zero GPU, zero VGGT-1B, solves in ~30 ms on CPU!"""
    L = b_end - a
    a0 = a - win_start
    c_init = np.zeros((L, 3), dtype=np.float64)
    for i in range(L):
        frac = (i + 1) / float(L + 1)
        c_init[i] = (1.0 - frac) * c_known[a - 1] + frac * c_known[b_end]
    if init_mode == "linear":
        return c_init

    # 1. Anchor-triangulated 3D points + 2-pt PnP RANSAC on holdout frames
    anc_pts_by_f = {fi: [] for fi in range(a, b_end)}
    for tr in tracks:
        anc_obs = [o for o in tr if is_anchor[o[0]]]
        if len(anc_obs) < 2:
            continue
        cs = np.array([c_known[o[0]] for o in anc_obs])
        ds = np.array([R_C_prior[o[0]] @ o[1] for o in anc_obs])
        if np.degrees(np.arccos(np.clip((ds @ ds.T).min(), -1.0, 1.0))) < 3.0:
            continue
        X = rc.triangulate_track_vec(cs, ds)
        if X is None or not np.all(np.isfinite(X)):
            continue
        ok_cnt = 0
        for o in anc_obs:
            Xc = R_C_prior[o[0]].T @ (X - c_known[o[0]])
            d = np.linalg.norm(Xc)
            if d < 0.14 or d > 7.0:
                continue
            xh = Xc / d
            if np.dot(xh, o[1]) < 0.5:
                continue
            err = f_avg * np.linalg.norm(o[2] @ xh)
            if err < 3.0:
                ok_cnt += 1
        if ok_cnt < 2:
            continue
        for o in tr:
            if a <= o[0] < b_end:
                anc_pts_by_f[o[0]].append((o[1], o[2], X))

    rng = np.random.default_rng(0)
    pnp_c = np.zeros((L, 3))
    pnp_w = np.zeros(L)
    for i in range(L):
        fi = a + i
        plist = anc_pts_by_f[fi]
        if len(plist) < 5:
            continue
        rays_arr = np.array([p[0] for p in plist])
        B_arr = np.array([p[1] for p in plist])
        X_arr = np.array([p[2] for p in plist])
        Rc = R_C_prior[fi]
        dirs_w = (Rc @ rays_arr.T).T
        I = np.eye(3)
        Ps = I[None, :, :] - dirs_w[:, :, None] * dirs_w[:, None, :]
        bs = np.einsum("nij,nj->ni", Ps, X_arr)
        best_cnt, best_c = 0, None
        m = len(plist)
        for _ in range(min(120, m * (m - 1) // 2)):
            p_i, p_j = rng.choice(m, size=2, replace=False)
            A = Ps[p_i] + Ps[p_j]
            if np.linalg.cond(A) > 1e5:
                continue
            cc = np.linalg.solve(A, bs[p_i] + bs[p_j])
            Xc = (X_arr - cc[None, :]) @ Rc
            d = np.linalg.norm(Xc, axis=1)
            ok = d > 0.12
            if ok.sum() <= best_cnt:
                continue
            xh = Xc[ok] / d[ok, None]
            cheir = (xh * rays_arr[ok]).sum(1) > 0.5
            err = f_avg * np.linalg.norm(np.einsum("mij,mj->mi", B_arr[ok], xh), axis=1)
            cnt = int((cheir & (err < 4.5)).sum())
            if cnt > best_cnt:
                best_cnt = cnt
                best_c = cc
        if best_c is not None and best_cnt >= 5:
            pnp_c[i] = best_c
            pnp_w[i] = min(best_cnt, 35) / 10.0

    # 2. Precompute inertial target second differences (lever-arm exact!)
    dt2 = dt * dt
    dd_imu = np.zeros((L, 3))
    B_w = np.zeros((L, 3, 3))
    for t in range(L):
        fi = a + t
        lever_dd = (R_G_prior[fi - 1] - 2.0 * R_G_prior[fi] + R_G_prior[fi + 1]) @ l_ic
        a_w = sgn * (R_G_prior[fi] @ a_bar_g[fi]) - (R_G_prior[fi] @ B_bar_g[fi]) @ b_a + g_w
        dd_imu[t] = lever_dd + a_w * dt2
        B_w[t] = R_G_prior[fi] @ B_bar_g[fi]

    # Filter rel_dirs to those touching at least one holdout frame and valid anchor/holdout
    active_dirs = []
    if init_mode == "convex_gta_imu":
        for f1, f2, t_w, wt in rel_dirs:
            in1 = a <= f1 < b_end
            in2 = a <= f2 < b_end
            ok1 = in1 or is_anchor[f1]
            ok2 = in2 or is_anchor[f2]
            if (in1 or in2) and ok1 and ok2:
                active_dirs.append((f1, f2, t_w, wt))

    # 3. Solve coupled IRLS linear system for [c_0..c_{L-1}, delta_g(3), delta_ba(3)] (3*L + 6 vars!)
    n_vars = 3 * L + 6
    dg_off = 3 * L
    dba_off = 3 * L + 3
    c_cur = c_init.copy()
    dg_cur = np.zeros(3)
    dba_cur = np.zeros(3)

    w_pnp_base = 1.0 / 0.020  # 20 mm base std per unit pnp_w
    w_acc_init = 300.0        # strong enough to bridge 1s occlusions cleanly
    w_vel_init = 8.0
    w_dir_base = 25.0         # 40 mm orthogonal std per unit direction weight

    for it in range(6):
        H = np.zeros((n_vars, n_vars), dtype=np.float64)
        g = np.zeros(n_vars, dtype=np.float64)

        # (a) Boundary-pinned velocity smoothness
        wv2 = w_vel_init ** 2
        for t in range(-1, L):
            p0 = c_known[a - 1] if t == -1 else c_cur[t]
            p1 = c_known[b_end] if t + 1 == L else c_cur[t + 1]
            r = p1 - p0
            if 0 <= t < L:
                s0 = 3 * t
                H[s0:s0+3, s0:s0+3] += wv2 * np.eye(3); g[s0:s0+3] -= wv2 * r
            if 0 <= t + 1 < L:
                s1 = 3 * (t + 1)
                H[s1:s1+3, s1:s1+3] += wv2 * np.eye(3); g[s1:s1+3] += wv2 * r
            if 0 <= t < L and 0 <= t + 1 < L:
                s0, s1 = 3 * t, 3 * (t + 1)
                H[s0:s0+3, s1:s1+3] -= wv2 * np.eye(3); H[s1:s1+3, s0:s0+3] -= wv2 * np.eye(3)

        # (b) Lever-arm IMU 2nd difference + delta_g + delta_ba (Huber weighted!)
        for t in range(L):
            pm = c_known[a - 1] if t == 0 else c_cur[t - 1]
            pc = c_cur[t]
            pp = c_known[b_end] if t == L - 1 else c_cur[t + 1]
            r = (pm - 2.0 * pc + pp) - dd_imu[t] - dg_cur * dt2 + (B_w[t] @ dba_cur) * dt2
            rn = np.linalg.norm(r)
            hub = min(1.0, (2.0 * dt2) / max(rn, 1e-12)) if it > 0 else 1.0
            wa2 = (w_acc_init ** 2) * hub
            # Jacobian blocks: (t-1, +I), (t, -2I), (t+1, +I), (dg, -dt2*I), (dba, +dt2*B_w[t])
            blocks = []
            if t - 1 >= 0: blocks.append((3 * (t - 1), np.eye(3)))
            blocks.append((3 * t, -2.0 * np.eye(3)))
            if t + 1 < L: blocks.append((3 * (t + 1), np.eye(3)))
            blocks.append((dg_off, -dt2 * np.eye(3)))
            blocks.append((dba_off, dt2 * B_w[t]))
            for s1, J1 in blocks:
                g[s1:s1+3] += wa2 * (J1.T @ r)
                for s2, J2 in blocks:
                    H[s1:s1+3, s2:s2+3] += wa2 * (J1.T @ J2)

        # Weak priors on delta_g (sigma=0.8) and delta_ba (sigma=0.5)
        H[dg_off:dg_off+3, dg_off:dg_off+3] += (1.0 / 0.8**2) * np.eye(3)
        g[dg_off:dg_off+3] += (1.0 / 0.8**2) * dg_cur
        H[dba_off:dba_off+3, dba_off:dba_off+3] += (1.0 / 0.5**2) * np.eye(3)
        g[dba_off:dba_off+3] += (1.0 / 0.5**2) * dba_cur

        # (c) Anchor-PnP observations (Huber-weighted!)
        for t in range(L):
            if pnp_w[t] <= 0:
                continue
            r = c_cur[t] - pnp_c[t]
            rn = np.linalg.norm(r)
            hub = min(1.0, 0.04 / max(rn, 1e-12)) if it > 0 else 1.0
            wp2 = (w_pnp_base ** 2) * pnp_w[t] * hub
            s = 3 * t
            H[s:s+3, s:s+3] += wp2 * np.eye(3)
            g[s:s+3] += wp2 * r

        # (d) Known-rotation relative translation directions: P_perp (c_f1 - c_f2) = 0 (Huber + cheirality gated!)
        for f1, f2, t_w, wt in active_dirs:
            c1 = c_cur[f1 - a] if (a <= f1 < b_end) else c_known[f1]
            c2 = c_cur[f2 - a] if (a <= f2 < b_end) else c_known[f2]
            diff = c1 - c2
            # Only trust if consistent with cheirality (or on iter 0)
            proj_along = float(np.dot(diff, t_w))
            if it > 0 and proj_along < -0.02:
                continue
            P = np.eye(3) - np.outer(t_w, t_w)
            r = P @ diff
            rn = np.linalg.norm(r)
            hub = min(1.0, 0.03 / max(rn, 1e-12)) if it > 0 else 1.0
            wd2 = (w_dir_base ** 2) * wt * hub
            in1 = a <= f1 < b_end
            in2 = a <= f2 < b_end
            if in1:
                s1 = 3 * (f1 - a)
                H[s1:s1+3, s1:s1+3] += wd2 * P
                g[s1:s1+3] += wd2 * r
            if in2:
                s2 = 3 * (f2 - a)
                H[s2:s2+3, s2:s2+3] += wd2 * P
                g[s2:s2+3] -= wd2 * r
            if in1 and in2:
                s1, s2 = 3 * (f1 - a), 3 * (f2 - a)
                H[s1:s1+3, s2:s2+3] -= wd2 * P
                H[s2:s2+3, s1:s1+3] -= wd2 * P

        H[np.diag_indices_from(H)] += 1e-4
        dx = np.linalg.solve(H, -g)
        c_cur += dx[:3 * L].reshape(L, 3)
        dg_cur += dx[dg_off:dg_off+3]
        dba_cur += dx[dba_off:dba_off+3]
        if np.max(np.abs(dx[:3 * L])) < 1e-4:
            break
    return c_cur


def solve_spherical_vi_ba(tracks, rel_dirs, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior,
                          dR_cam_gyro, a_bar_g, B_bar_g, R_G_prior, R_gc, sgn, b_a, g_w, l_ic, dt,
                          fx, fy, proj_mode="spherical", imu_mode="lever_tri", init_mode="convex_gta_imu",
                          w_acc_imu=380.0, huber_acc_mps2=2.2, use_rot_grav_jac=True):
    """4-Stage Progressive Vectorized Schur-Complement Spherical Visual-Inertial BA.
    Camera augmented state: [cam_0..cam_{L-1}, delta_g(3), delta_ba(3)] (L*dof + 6 vars)."""
    L = b_end - a
    n_win = win_end - win_start
    f_avg = 0.5 * (fx + fy)
    dt2 = dt * dt
    R_C = R_C_prior[win_start:win_end].copy()
    c = c_known[win_start:win_end].copy()

    # Pure-CPU Convex Global Translation Averaging + Anchor-PnP + Lever-Arm IMU Init!
    c_init_150 = convex_init_gta_pnp_imu(
        tracks, rel_dirs, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior,
        a_bar_g, B_bar_g, R_G_prior, R_gc, sgn, b_a, g_w, l_ic, dt, f_avg, init_mode=init_mode
    )
    c[a - win_start:b_end - win_start] = c_init_150.copy()
    delta_g = np.zeros(3, dtype=np.float64)
    delta_ba = np.zeros(3, dtype=np.float64)

    free_idx = np.full(n_win, -1, dtype=np.int32)
    for i in range(L):
        free_idx[a - win_start + i] = i

    # Pre-slice inertial body-frame preintegrated quantities on [win_start, win_end)
    a_bar_w = a_bar_g[win_start:win_end]
    B_bar_w = B_bar_g[win_start:win_end]
    R_gc_T = R_gc.T
    l_ic_cam = R_gc_T @ l_ic  # lever arm in camera frame

    def triangulate_balanced(c_cur, R_cur, max_px_init=12.0, min_d=0.15, max_pts=1600):
        cand_X, cand_obs, cand_fset = [], [], []
        for tr in tracks:
            valid_o = [o for o in tr if is_anchor[o[0]] or (a <= o[0] < b_end)]
            if len(valid_o) < 3:
                continue
            if not any(a <= o[0] < b_end for o in valid_o):
                continue
            lidx = [o[0] - win_start for o in valid_o]
            cs = c_cur[lidx]
            ds = np.array([R_cur[li] @ o[1] for li, o in zip(lidx, valid_o)])
            if np.degrees(np.arccos(np.clip((ds @ ds.T).min(), -1.0, 1.0))) < 2.0:
                continue
            X = rc.triangulate_track_vec(cs, ds)
            if X is None or not np.all(np.isfinite(X)):
                continue
            good_o = []
            for li, o in zip(lidx, valid_o):
                Xc = R_cur[li].T @ (X - c_cur[li])
                d = np.linalg.norm(Xc)
                if d < min_d or d > 7.5:
                    continue
                xh = Xc / d
                if np.dot(xh, o[1]) < 0.4:
                    continue
                if proj_mode == "spherical":
                    err = f_avg * np.linalg.norm(o[2] @ xh)
                else:
                    if Xc[2] < 0.12 or o[1][2] < 0.28:
                        continue
                    err = np.hypot(fx * (Xc[0] / Xc[2] - o[1][0] / o[1][2]),
                                   fy * (Xc[1] / Xc[2] - o[1][1] / o[1][2]))
                if err < max_px_init:
                    good_o.append((li, o[1], o[2]))
            if len(good_o) < 3:
                continue
            fset = [free_idx[li] for li, _, _ in good_o if free_idx[li] >= 0]
            if not fset:
                continue
            cand_X.append(X); cand_obs.append(good_o); cand_fset.append(fset)

        n_cand = len(cand_X)
        if n_cand == 0:
            return np.zeros((0, 3)), np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, 3)), np.zeros((0, 2, 3))

        if n_cand <= max_pts:
            chosen = list(range(n_cand))
        else:
            chosen_set = set()
            frame_cov = np.zeros(L, dtype=int)
            by_len = np.argsort([-len(o) for o in cand_obs])
            by_frame = [[] for _ in range(L)]
            for idx in by_len:
                for fi_f in cand_fset[idx]:
                    by_frame[fi_f].append(idx)
            for fi_f in np.argsort([len(lst) for lst in by_frame]):
                for idx in by_frame[fi_f]:
                    if frame_cov[fi_f] >= 45 or len(chosen_set) >= max_pts:
                        break
                    if idx not in chosen_set:
                        chosen_set.add(idx)
                        for ff in cand_fset[idx]:
                            frame_cov[ff] += 1
            for idx in by_len:
                if len(chosen_set) >= max_pts:
                    break
                chosen_set.add(int(idx))
            chosen = sorted(chosen_set)

        X_arr = np.array([cand_X[i] for i in chosen], dtype=np.float64)
        obs_cam, obs_pt, obs_ray, obs_B = [], [], [], []
        for new_pid, orig_i in enumerate(chosen):
            for li, ray, B in cand_obs[orig_i]:
                obs_cam.append(li); obs_pt.append(new_pid); obs_ray.append(ray); obs_B.append(B)
        return (X_arr, np.array(obs_cam, np.int32), np.array(obs_pt, np.int32),
                np.array(obs_ray, np.float64), np.array(obs_B, np.float64))

    def add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dba_cur, dof, w_vel=8.0):
        a0 = a - win_start
        dg_off = L * dof
        dba_off = L * dof + 3

        # 1. Tiny velocity conditioning prior
        wv2 = w_vel * w_vel
        for t in range(-1, L):
            r = c_cur[a0 + t + 1] - c_cur[a0 + t]
            if 0 <= t < L:
                si = t * dof
                H_aug[si:si+3, si:si+3] += wv2 * np.eye(3); g_aug[si:si+3] -= wv2 * r
            if 0 <= t + 1 < L:
                sj = (t + 1) * dof
                H_aug[sj:sj+3, sj:sj+3] += wv2 * np.eye(3); g_aug[sj:sj+3] += wv2 * r
            if 0 <= t < L and 0 <= t + 1 < L:
                si, sj = t * dof, (t + 1) * dof
                H_aug[si:si+3, sj:sj+3] -= wv2 * np.eye(3); H_aug[sj:sj+3, si:si+3] -= wv2 * np.eye(3)

        # 2. Inertial Acceleration factor (Huber-weighted, exact lever arm + body bias + rotation-coupled gravity!)
        if imu_mode == "none":
            wa2 = 110.0 ** 2
            for t in range(L):
                r = c_cur[a0 + t - 1] - 2.0 * c_cur[a0 + t] + c_cur[a0 + t + 1]
                for i1, k1 in [(t - 1, 1.0), (t, -2.0), (t + 1, 1.0)]:
                    if 0 <= i1 < L:
                        s1 = i1 * dof
                        g_aug[s1:s1+3] += wa2 * k1 * r
                        for i2, k2 in [(t - 1, 1.0), (t, -2.0), (t + 1, 1.0)]:
                            if 0 <= i2 < L:
                                s2 = i2 * dof
                                H_aug[s1:s1+3, s2:s2+3] += wa2 * k1 * k2 * np.eye(3)
        else:
            for t in range(L):
                li = a0 + t
                Rm_g = R_cur[li - 1] @ R_gc_T
                Rc_g = R_cur[li] @ R_gc_T
                Rp_g = R_cur[li + 1] @ R_gc_T
                v_a = sgn * a_bar_w[li] - B_bar_w[li] @ (b_a + dba_cur)
                lever_dd = (Rm_g - 2.0 * Rc_g + Rp_g) @ l_ic
                a_w = Rc_g @ v_a + g_w + dg_cur
                r = (c_cur[li - 1] - 2.0 * c_cur[li] + c_cur[li + 1]) - lever_dd - a_w * dt2

                # Huber robust weight against 4g clipping / IMU dropouts!
                rn = np.linalg.norm(r)
                hub = min(1.0, (huber_acc_mps2 * dt2) / max(rn, 1e-12))
                wa2 = (w_acc_imu * w_acc_imu) * hub

                blocks = []
                if t - 1 >= 0:
                    blocks.append(((t - 1) * dof, np.eye(3)))
                blocks.append((t * dof, -2.0 * np.eye(3)))
                if t + 1 < L:
                    blocks.append(((t + 1) * dof, np.eye(3)))
                blocks.append((dg_off, -dt2 * np.eye(3)))
                blocks.append((dba_off, dt2 * (Rc_g @ B_bar_w[li])))

                if dof == 6 and use_rot_grav_jac:
                    # Exact rotation Jacobian: d(r)/d(theta_t) = R_C[li] @ [R_gc^T (dt2 * v_a - 2 * l_ic)]_x
                    v_cam = R_gc_T @ (dt2 * v_a - 2.0 * l_ic)
                    J_th_c = R_cur[li] @ skew_mat(v_cam)
                    blocks.append((t * 6 + 3, J_th_c))
                    if t - 1 >= 0:
                        blocks.append(((t - 1) * 6 + 3, R_cur[li - 1] @ skew_mat(l_ic_cam)))
                    if t + 1 < L:
                        blocks.append(((t + 1) * 6 + 3, R_cur[li + 1] @ skew_mat(l_ic_cam)))

                for s1, J1 in blocks:
                    g_aug[s1:s1+3] += wa2 * (J1.T @ r)
                    for s2, J2 in blocks:
                        H_aug[s1:s1+3, s2:s2+3] += wa2 * (J1.T @ J2)

        # Priors on delta_g (sigma=0.8 m/s^2) and delta_ba (sigma=0.5 m/s^2)
        H_aug[dg_off:dg_off+3, dg_off:dg_off+3] += (1.0 / 0.8**2) * np.eye(3)
        g_aug[dg_off:dg_off+3] += (1.0 / 0.8**2) * dg_cur
        H_aug[dba_off:dba_off+3, dba_off:dba_off+3] += (1.0 / 0.5**2) * np.eye(3)
        g_aug[dba_off:dba_off+3] += (1.0 / 0.5**2) * dba_cur

        # 3. Gyro relative-rotation prior in 6-DoF mode (using endpoint-bias-consistent dR_cam_gyro!)
        if dof == 6:
            w2g = (1.0 / np.radians(0.15)) ** 2
            for step_g in range(-1, L):
                li0, li1 = a0 + step_g, a0 + step_g + 1
                dR_g = dR_cam_gyro[win_start + li0]
                r = Rot.from_matrix((R_cur[li0] @ dR_g).T @ R_cur[li1]).as_rotvec()
                J0 = -dR_g.T
                if 0 <= step_g < L:
                    s0 = step_g * 6 + 3
                    H_aug[s0:s0+3, s0:s0+3] += w2g * (J0.T @ J0)
                    g_aug[s0:s0+3] += w2g * (J0.T @ r)
                if 0 <= step_g + 1 < L:
                    s1 = (step_g + 1) * 6 + 3
                    H_aug[s1:s1+3, s1:s1+3] += w2g * np.eye(3)
                    g_aug[s1:s1+3] += w2g * r
                if 0 <= step_g < L and 0 <= step_g + 1 < L:
                    s0, s1 = step_g * 6 + 3, (step_g + 1) * 6 + 3
                    H_aug[s0:s0+3, s1:s1+3] += w2g * J0.T
                    H_aug[s1:s1+3, s0:s0+3] += w2g * J0

    def run_schur(c_cur, R_cur, dg_cur, dba_cur, X, obs_cam, obs_pt, obs_ray, obs_B, dof=3, n_iter=18, cauchy_px=2.0):
        n_pts = len(X)
        if n_pts < 10:
            return c_cur, R_cur, dg_cur, dba_cur, X, np.inf
        cam_fidx = free_idx[obs_cam]
        is_free_obs = cam_fidx >= 0
        lam = 1e-2
        n_c = L * dof
        obs_xn = obs_ray[:, 0] / np.maximum(obs_ray[:, 2], 1e-6)
        obs_yn = obs_ray[:, 1] / np.maximum(obs_ray[:, 2], 1e-6)

        for _ in range(n_iter):
            Rc_obs = R_cur[obs_cam]
            Xc = np.einsum("nji,nj->ni", Rc_obs, X[obs_pt] - c_cur[obs_cam])

            if proj_mode == "spherical":
                d = np.maximum(np.linalg.norm(Xc, axis=1), 0.05)
                xh = Xc / d[:, None]
                cheir = (xh * obs_ray).sum(1)
                e_raw = np.einsum("mij,mj->mi", obs_B, xh)  # (M, 2)
                e = f_avg * e_raw
                r2 = e[:, 0] * e[:, 0] + e[:, 1] * e[:, 1]
                w = np.where((d > 0.12) & (cheir > 0.3), 1.0 / (1.0 + r2 / (cauchy_px * cauchy_px)), 0.0)
                # Exact spherical tangent Jacobian: Jp = (f_avg / d) * (B - e_raw[:, :, None] * xh[:, None, :])
                Jp = (f_avg / d)[:, None, None] * (obs_B - e_raw[:, :, None] * xh[:, None, :])
            else:
                z = np.maximum(Xc[:, 2], 0.05)
                inv_z = 1.0 / z; inv_z2 = inv_z * inv_z
                ex = fx * (Xc[:, 0] * inv_z - obs_xn)
                ey = fy * (Xc[:, 1] * inv_z - obs_yn)
                e = np.stack([ex, ey], axis=1)
                w = np.where(Xc[:, 2] > 0.12, 1.0 / (1.0 + (ex * ex + ey * ey) / (cauchy_px * cauchy_px)), 0.0)
                Jp = np.zeros((len(obs_cam), 2, 3), dtype=np.float64)
                Jp[:, 0, 0] = fx * inv_z; Jp[:, 0, 2] = -fx * Xc[:, 0] * inv_z2
                Jp[:, 1, 1] = fy * inv_z; Jp[:, 1, 2] = -fy * Xc[:, 1] * inv_z2

            J_X = np.einsum("mij,mkj->mik", Jp, Rc_obs)
            J_c = -J_X

            wJ_X = w[:, None, None] * J_X
            H_pp = np.zeros((n_pts, 3, 3), dtype=np.float64)
            g_p = np.zeros((n_pts, 3), dtype=np.float64)
            np.add.at(H_pp, obs_pt, np.einsum("mij,mik->mjk", wJ_X, J_X))
            np.add.at(g_p, obs_pt, np.einsum("mij,mi->mj", wJ_X, e))
            H_pp[:, 0, 0] += lam + 1e-4; H_pp[:, 1, 1] += lam + 1e-4; H_pp[:, 2, 2] += lam + 1e-4
            H_pp_inv = np.linalg.inv(H_pp)

            f_mask = is_free_obs
            f_cam = cam_fidx[f_mask]; f_pt = obs_pt[f_mask]
            f_w = w[f_mask]; f_e = e[f_mask]; f_JX = J_X[f_mask]
            if dof == 3:
                f_Jcam = J_c[f_mask]
            else:
                Xc_f = Xc[f_mask]; Jp_f = Jp[f_mask]
                skew = np.zeros((len(Xc_f), 3, 3), dtype=np.float64)
                skew[:, 0, 1] = -Xc_f[:, 2]; skew[:, 0, 2] = Xc_f[:, 1]
                skew[:, 1, 0] = Xc_f[:, 2];  skew[:, 1, 2] = -Xc_f[:, 0]
                skew[:, 2, 0] = -Xc_f[:, 1]; skew[:, 2, 1] = Xc_f[:, 0]
                f_Jcam = np.concatenate([J_c[f_mask], np.einsum("mij,mjk->mik", Jp_f, skew)], axis=2)

            wf_Jcam = f_w[:, None, None] * f_Jcam
            H_cc_diag = np.zeros((L, dof, dof), dtype=np.float64)
            g_c_arr = np.zeros((L, dof), dtype=np.float64)
            np.add.at(H_cc_diag, f_cam, np.einsum("mij,mik->mjk", wf_Jcam, f_Jcam))
            np.add.at(g_c_arr, f_cam, np.einsum("mij,mi->mj", wf_Jcam, f_e))

            H_cp_obs = np.einsum("mij,mik->mjk", wf_Jcam, f_JX)
            H_cp_mat = np.zeros((n_c, n_pts * 3), dtype=np.float64)
            row_base = f_cam * dof; col_base = f_pt * 3
            for r_off in range(dof):
                for c_off in range(3):
                    np.add.at(H_cp_mat, (row_base + r_off, col_base + c_off), H_cp_obs[:, r_off, c_off])

            H_cp_3d = H_cp_mat.reshape(n_c, n_pts, 3)
            Y_3d = np.einsum("kni,nij->knj", H_cp_3d, H_pp_inv)
            S_mat = Y_3d.reshape(n_c, n_pts * 3) @ H_cp_mat.T
            rhs_schur = np.einsum("kni,ni->k", Y_3d, g_p)

            H_aug = np.zeros((n_c + 6, n_c + 6), dtype=np.float64)
            g_aug = np.zeros(n_c + 6, dtype=np.float64)
            for ci in range(L):
                H_aug[ci*dof:(ci+1)*dof, ci*dof:(ci+1)*dof] = H_cc_diag[ci]
            g_aug[:n_c] = g_c_arr.ravel()
            add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dba_cur, dof)

            A_red = H_aug.copy()
            A_red[:n_c, :n_c] -= S_mat
            A_red[np.diag_indices_from(A_red)] += lam + 1e-3
            b_red = -g_aug
            b_red[:n_c] += rhs_schur
            try:
                dx_aug = np.linalg.solve(A_red, b_red)
            except np.linalg.LinAlgError:
                lam *= 10.0; continue

            dx_c = dx_aug[:n_c]
            dx_dg = dx_aug[n_c:n_c+3]
            dx_dba = dx_aug[n_c+3:n_c+6]
            H_pc_dxc = (H_cp_mat.T @ dx_c).reshape(n_pts, 3)
            dx_p = -np.einsum("nij,nj->ni", H_pp_inv, g_p + H_pc_dxc)

            dx_c_2d = dx_c.reshape(L, dof)
            dc_norm = np.linalg.norm(dx_c_2d[:, :3], axis=1)
            dx_c_2d[:, :3] *= np.where(dc_norm > 0.08, 0.08 / np.maximum(dc_norm, 1e-9), 1.0)[:, None]
            if dof == 6:
                dr_norm = np.linalg.norm(dx_c_2d[:, 3:6], axis=1)
                dx_c_2d[:, 3:6] *= np.where(dr_norm > 0.05, 0.05 / np.maximum(dr_norm, 1e-9), 1.0)[:, None]

            a0 = a - win_start
            c_cur[a0:a0 + L] += dx_c_2d[:, :3]
            if dof == 6:
                for ci in range(L):
                    R_cur[a0 + ci] = R_cur[a0 + ci] @ Rot.from_rotvec(dx_c_2d[ci, 3:6]).as_matrix()
            dg_cur = dg_cur + np.clip(dx_dg, -0.5, 0.5)
            dba_cur = dba_cur + np.clip(dx_dba, -0.5, 0.5)
            X = X + np.clip(dx_p, -0.2, 0.2)
            if np.max(np.abs(dx_c_2d[:, :3])) < 1e-4:
                break
            lam = max(lam * 0.7, 1e-4)

        Xc = np.einsum("nji,nj->ni", R_cur[obs_cam], X[obs_pt] - c_cur[obs_cam])
        d = np.maximum(np.linalg.norm(Xc, axis=1), 0.05)
        xh = Xc / d[:, None]
        err_px = f_avg * np.linalg.norm(np.einsum("mij,mj->mi", obs_B, xh), axis=1)
        return c_cur, R_cur, dg_cur, dba_cur, X, float(np.median(err_px))

    # 4-stage progressive refinement (from convex GTA+PnP+IMU init -> sub-pixel 6-DoF Spherical VI-BA!)
    X, oc, op, oray, oB = triangulate_balanced(c, R_C, max_px_init=14.0, min_d=0.15, max_pts=1600)
    c, R_C, delta_g, delta_ba, X, _ = run_schur(c, R_C, delta_g, delta_ba, X, oc, op, oray, oB, dof=3, n_iter=15, cauchy_px=2.8)
    X, oc, op, oray, oB = triangulate_balanced(c, R_C, max_px_init=6.5, min_d=0.15, max_pts=1600)
    c, R_C, delta_g, delta_ba, X, _ = run_schur(c, R_C, delta_g, delta_ba, X, oc, op, oray, oB, dof=3, n_iter=15, cauchy_px=2.0)
    X, oc, op, oray, oB = triangulate_balanced(c, R_C, max_px_init=4.5, min_d=0.15, max_pts=1600)
    c, R_C, delta_g, delta_ba, X, _ = run_schur(c, R_C, delta_g, delta_ba, X, oc, op, oray, oB, dof=3, n_iter=12, cauchy_px=1.5)
    X, oc, op, oray, oB = triangulate_balanced(c, R_C, max_px_init=3.8, min_d=0.15, max_pts=1600)
    c, R_C, delta_g, delta_ba, X, med_px = run_schur(c, R_C, delta_g, delta_ba, X, oc, op, oray, oB, dof=6, n_iter=20, cauchy_px=1.25)

    a0 = a - win_start
    return c[a0:a0 + L], R_C[a0:a0 + L], c_init_150, len(X), len(oc), med_px, delta_g, delta_ba


def test_jacobians():
    """Finite-difference verification of BOTH spherical bearing Jacobians AND rotation-coupled lever-arm accel Jacobians."""
    rng = np.random.default_rng(123)
    f_avg = 230.0
    Rc = Rot.random(random_state=rng).as_matrix()
    c = rng.normal(0, 0.5, 3)
    X = c + Rc @ np.array([0.8, -0.5, 0.15])  # extreme wide angle (theta ~ 81 deg!)
    u = (Rc.T @ (X - c))
    u = u / np.linalg.norm(u)
    u = Rot.from_rotvec(rng.normal(0, 0.03, 3)).as_matrix() @ u
    B = make_tangent_basis(u[None, :])[0]

    def sph_res(c_, Rc_, X_):
        Xc = Rc_.T @ (X_ - c_)
        d = np.linalg.norm(Xc)
        return f_avg * (B @ (Xc / d))

    Xc = Rc.T @ (X - c)
    d = np.linalg.norm(Xc)
    xh = Xc / d
    e_raw = B @ xh
    Jp = (f_avg / d) * (B - np.outer(e_raw, xh))
    JX_an = Jp @ Rc.T
    Jc_an = -JX_an
    Jth_an = Jp @ skew_mat(Xc)

    eps = 1e-7
    JX_fd = np.zeros((2, 3)); Jc_fd = np.zeros((2, 3)); Jth_fd = np.zeros((2, 3))
    for k in range(3):
        dv = np.zeros(3); dv[k] = eps
        JX_fd[:, k] = (sph_res(c, Rc, X + dv) - sph_res(c, Rc, X - dv)) / (2 * eps)
        Jc_fd[:, k] = (sph_res(c + dv, Rc, X) - sph_res(c - dv, Rc, X)) / (2 * eps)
        Jth_fd[:, k] = (sph_res(c, Rc @ Rot.from_rotvec(dv).as_matrix(), X) - sph_res(c, Rc @ Rot.from_rotvec(-dv).as_matrix(), X)) / (2 * eps)

    err_sph = max(np.max(np.abs(JX_an - JX_fd)), np.max(np.abs(Jc_an - Jc_fd)), np.max(np.abs(Jth_an - Jth_fd)))
    print(f"Spherical bearing Jacobian max abs err (theta~81 deg): {err_sph:.3e}")

    # Test rotation-coupled lever-arm accel Jacobian
    R_gc = Rot.random(random_state=rng).as_matrix()
    R_gc_T = R_gc.T
    Rm, Rc_, Rp = [Rot.random(random_state=rng).as_matrix() for _ in range(3)]
    cm, cc, cp = [rng.normal(0, 0.5, 3) for _ in range(3)]
    a_bar = rng.normal(0, 5.0, 3)
    B_bar = Rot.random(random_state=rng).as_matrix()
    b_a = rng.normal(0, 0.3, 3); dba = rng.normal(0, 0.1, 3)
    g_w = np.array([0.0, 0.0, -9.81]); dg = rng.normal(0, 0.2, 3)
    l_ic = rng.normal(0, 0.05, 3)
    dt2 = (1.0 / 30.0) ** 2

    def acc_res(Rm_, Rc__, Rp_, dg_, dba_):
        Rmg, Rcg, Rpg = Rm_ @ R_gc_T, Rc__ @ R_gc_T, Rp_ @ R_gc_T
        v_a = a_bar - B_bar @ (b_a + dba_)
        return (cm - 2*cc + cp) - (Rmg - 2*Rcg + Rpg) @ l_ic - (Rcg @ v_a + g_w + dg_) * dt2

    v_a = a_bar - B_bar @ (b_a + dba)
    Jth_c_an = Rc_ @ skew_mat(R_gc_T @ (dt2 * v_a - 2.0 * l_ic))
    Jth_m_an = Rm @ skew_mat(R_gc_T @ l_ic)
    Jth_p_an = Rp @ skew_mat(R_gc_T @ l_ic)
    Jdg_an = -dt2 * np.eye(3)
    Jdba_an = dt2 * ((Rc_ @ R_gc_T) @ B_bar)

    Jth_c_fd, Jth_m_fd, Jth_p_fd, Jdg_fd, Jdba_fd = [np.zeros((3, 3)) for _ in range(5)]
    for k in range(3):
        dv = np.zeros(3); dv[k] = eps
        Jth_c_fd[:, k] = (acc_res(Rm, Rc_ @ Rot.from_rotvec(dv).as_matrix(), Rp, dg, dba) - acc_res(Rm, Rc_ @ Rot.from_rotvec(-dv).as_matrix(), Rp, dg, dba)) / (2 * eps)
        Jth_m_fd[:, k] = (acc_res(Rm @ Rot.from_rotvec(dv).as_matrix(), Rc_, Rp, dg, dba) - acc_res(Rm @ Rot.from_rotvec(-dv).as_matrix(), Rc_, Rp, dg, dba)) / (2 * eps)
        Jth_p_fd[:, k] = (acc_res(Rm, Rc_, Rp @ Rot.from_rotvec(dv).as_matrix(), dg, dba) - acc_res(Rm, Rc_, Rp @ Rot.from_rotvec(-dv).as_matrix(), dg, dba)) / (2 * eps)
        Jdg_fd[:, k] = (acc_res(Rm, Rc_, Rp, dg + dv, dba) - acc_res(Rm, Rc_, Rp, dg - dv, dba)) / (2 * eps)
        Jdba_fd[:, k] = (acc_res(Rm, Rc_, Rp, dg, dba + dv) - acc_res(Rm, Rc_, Rp, dg, dba - dv)) / (2 * eps)

    err_acc = max(np.max(np.abs(Jth_c_an - Jth_c_fd)), np.max(np.abs(Jth_m_an - Jth_m_fd)),
                  np.max(np.abs(Jth_p_an - Jth_p_fd)), np.max(np.abs(Jdg_an - Jdg_fd)), np.max(np.abs(Jdba_an - Jdba_fd)))
    print(f"Rotation-coupled lever-arm accel Jacobian max abs err: {err_acc:.3e}")
    assert err_sph < 1e-6 and err_acc < 1e-6, "Jacobian check failed!"
    print("ALL JACOBIAN TESTS PASSED!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-jacobians", action="store_true")
    ap.add_argument("--tag", default="e_full")
    ap.add_argument("--proj", choices=["spherical", "pinhole"], default="spherical")
    ap.add_argument("--imu_mode", choices=["lever_tri", "none"], default="lever_tri")
    ap.add_argument("--klt_mode", choices=["gyro_aruco", "orca_klt"], default="gyro_aruco")
    ap.add_argument("--init_mode", choices=["convex_gta_imu", "pnp_imu", "linear"], default="convex_gta_imu")
    ap.add_argument("--gyro_mode", choices=["endpoint_bias", "orca_gyro"], default="endpoint_bias")
    ap.add_argument("--tgc_src", choices=["orca_sampson", "local_ba"], default="orca_sampson")
    ap.add_argument("--w_acc", type=float, default=380.0)
    ap.add_argument("--huber_acc", type=float, default=2.2)
    ap.add_argument("--no_rot_grav_jac", action="store_true")
    ap.add_argument("--no_tgi", action="store_true")
    ap.add_argument("--td_cam_ms", type=float, default=0.0)
    args = ap.parse_args()

    if args.test_jacobians:
        test_jacobians()
        return

    t_all = pq.read_table(ra.PARQUET)
    gAw_all = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
    gBw_all = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
    ps_all = np.stack(t_all["pose_source"].to_numpy())

    if args.tgc_src == "orca_sampson":
        tgc_d = json.load(open(ORCA / "tgc_sampson.json"))
        Tgc_rig = {
            "A": (np.array(tgc_d["ep1_A"]["R_gc"]), np.array(tgc_d["ep1_A"]["t_gc_mm"]) / 1000.0),
            "B": (np.array(tgc_d["ep1_B"]["R_gc"]), np.array(tgc_d["ep1_B"]["t_gc_mm"]) / 1000.0),
        }
    else:
        tgc_d = json.load(open(OUT / "tgc_local_ba.json"))["fixed_td0"]
        Tgc_rig = {
            "A": (np.array(tgc_d["ep1_A"]["R_gc"]), np.array(tgc_d["ep1_A"]["t_gc_mm"]) / 1000.0),
            "B": (np.array(tgc_d["ep1_B"]["R_gc"]), np.array(tgc_d["ep1_B"]["t_gc_mm"]) / 1000.0),
        }

    print(f"=== ROUTE E ({args.tag}) | proj={args.proj} imu={args.imu_mode} klt={args.klt_mode} "
          f"init={args.init_mode} gyro={args.gyro_mode} tgc={args.tgc_src} w_acc={args.w_acc} no_tgi={args.no_tgi} td_cam={args.td_cam_ms}ms ===")

    results = {}
    trajs_save = {}
    t_global0 = time.time()

    for ep, cfg in ra.EP_CFG.items():
        off, n = cfg["off"], cfg["n"]
        hold = np.zeros(n, dtype=bool)
        for a, b in cfg["hold"]:
            hold[a:b] = True
        t_frames = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")["t_rel_s"].to_numpy()
        print(f"\n==================== {ep} (n={n}) ====================")

        for grip, g_all in [("A", gAw_all), ("B", gBw_all)]:
            P = g_all[off:off+n]
            p_G_ref = P[:, :3].copy()
            R_G_ref = Rot.from_quat(P[:, 3:7]).as_matrix()
            ps = ps_all[off:off+n, 0 if grip == "A" else 1] == 1
            non_hold = (~hold) & ps
            K, D = ra.load_calib_640(grip)
            R_gc, t_gc = Tgc_rig[grip]

            # Optional td_cam_ms shift: shift non-holdout anchor poses to camera exposure time t_k + td_cam_ms
            # (strictly interpolating inside non_hold segments so ZERO holdout leakage!)
            if abs(args.td_cam_ms) > 1e-6:
                p_G = p_G_ref.copy()
                R_G = R_G_ref.copy()
                slerp_ref = Slerp(t_frames, Rot.from_matrix(R_G_ref))
                for k in range(1, n - 1):
                    # Only shift if k and neighbor in shift direction are both non-holdout!
                    nbr = k + 1 if args.td_cam_ms > 0 else k - 1
                    if non_hold[k] and non_hold[nbr]:
                        ts = t_frames[k] + args.td_cam_ms * 1e-3
                        frac = (ts - t_frames[k]) / (t_frames[nbr] - t_frames[k])
                        p_G[k] = (1.0 - frac) * p_G_ref[k] + frac * p_G_ref[nbr]
                        R_G[k] = slerp_ref(ts).as_matrix()
                # Also shift boundary frames a-1 (using a-2..a-1 extrapolation) and b_end (using b_end..b_end+1)
                for a, b_end in cfg["hold"]:
                    frac_step = (args.td_cam_ms * 1e-3) / float(np.median(np.diff(t_frames)))
                    # Boundary a-1: extrapolate from [a-2, a-1] (both non-holdout!)
                    if args.td_cam_ms > 0 and non_hold[a - 2] and non_hold[a - 1]:
                        p_G[a - 1] = p_G_ref[a - 1] + frac_step * (p_G_ref[a - 1] - p_G_ref[a - 2])
                        dR_prev = R_G_ref[a - 2].T @ R_G_ref[a - 1]
                        R_G[a - 1] = R_G_ref[a - 1] @ Rot.from_rotvec(frac_step * Rot.from_matrix(dR_prev).as_rotvec()).as_matrix()
            else:
                p_G, R_G = p_G_ref, R_G_ref

            imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[grip]}.parquet")
            t_imu = imu["t_rel_s"].to_numpy()
            gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
            acc = np.column_stack([imu["accel_x"].to_numpy(), imu["accel_y"].to_numpy(), imu["accel_z"].to_numpy()])

            R_G_est, dR_g_steps, td, R_gi, b_g, g_med = fit_gyro_robust_and_endpoint_bias(
                R_G, t_imu, gyro, t_frames, non_hold, cfg["hold"], mode=args.gyro_mode
            )
            dR_cam_gyro = np.einsum("ji,njk,kl->nil", R_gc, dR_g_steps, R_gc)

            a_bar_g, B_bar_g, dt, clip_flag = preintegrate_accel_body_triangular(
                t_imu, gyro, acc, t_frames, td, b_g, R_gi
            )
            sgn, b_a, g_w, t_gi, acc_med = fit_accel_lever_model(
                p_G, R_G, a_bar_g, B_bar_g, dt, non_hold, clip_flag
            )
            if args.no_tgi:
                t_gi = np.zeros(3)
            l_ic = t_gc - t_gi

            print(f"\n--- {ep} Gripper {grip} (t_gc={np.round(t_gc*1000,1)}, t_gi={np.round(t_gi*1000,1)}, "
                  f"l_ic={np.round(l_ic*1000,1)} mm, acc_med={acc_med:.2f} m/s^2) ---")
            R_C_prior = np.einsum("nij,jk->nik", R_G_est, R_gc)
            c_known = p_G + np.einsum("nij,j->ni", R_G, t_gc)
            frames = ra.load_video_gray(grip, off, n)

            p_full = p_G_ref.copy()
            win_recs = []
            all_errs, all_rot_errs, all_init_errs = [], [], []

            for (a, b_end) in cfg["hold"]:
                t_w = time.time()
                ws, we = max(0, a - 120), min(n, b_end + 120)
                tracks, rel_dirs = build_local_tracks_and_rel_dirs(
                    frames, ws, we, K, D, ra.MASK_X[grip], R_C_prior, dR_cam_gyro, klt_mode=args.klt_mode
                )
                c_opt, R_C_opt, c_init_150, n_pts, n_obs, med_px, dg, dba = solve_spherical_vi_ba(
                    tracks, rel_dirs, a, b_end, ws, we, non_hold, c_known, R_C_prior, dR_cam_gyro,
                    a_bar_g, B_bar_g, R_G_est, R_gc, sgn, b_a, g_w, l_ic, dt, K[0, 0], K[1, 1],
                    proj_mode=args.proj, imu_mode=args.imu_mode, init_mode=args.init_mode,
                    w_acc_imu=args.w_acc, huber_acc_mps2=args.huber_acc,
                    use_rot_grav_jac=(not args.no_rot_grav_jac)
                )
                R_G_opt = np.einsum("nij,kj->nik", R_C_opt, R_gc)
                p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, t_gc)
                p_G_init = c_init_150 - np.einsum("nij,j->ni", R_G_est[a:b_end], t_gc)

                # If td_cam_ms != 0, shift estimated trajectory BACK by -td_cam_ms to exact reference timestamps t_k!
                if abs(args.td_cam_ms) > 1e-6:
                    p_ext = np.vstack([p_G[a - 1:a], p_G_opt, p_G[b_end:b_end + 1]])
                    t_ext = t_frames[a - 1:b_end + 1] + args.td_cam_ms * 1e-3
                    p_G_opt = np.column_stack([np.interp(t_frames[a:b_end], t_ext, p_ext[:, ax]) for ax in range(3)])

                p_full[a:b_end] = p_G_opt
                err_mm = np.linalg.norm(p_G_opt - p_G_ref[a:b_end], axis=1) * 1000.0
                err_init = np.linalg.norm(p_G_init - p_G_ref[a:b_end], axis=1) * 1000.0
                dR = R_G_opt.swapaxes(1, 2) @ R_G_ref[a:b_end]
                rot_err = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
                all_errs.append(err_mm); all_rot_errs.append(rot_err); all_init_errs.append(err_init)
                dt_s = time.time() - t_w
                rec = {
                    "win": [a, b_end], "dt_s": round(dt_s, 1),
                    "n_dirs": len(rel_dirs), "n_pts": n_pts, "n_obs": n_obs, "reproj_med_px": round(med_px, 2),
                    "delta_g_norm": round(float(np.linalg.norm(dg)), 3),
                    "delta_ba_norm": round(float(np.linalg.norm(dba)), 3),
                    "init_mean_mm": float(np.mean(err_init)),
                    "mean_mm": float(np.mean(err_mm)), "rms_mm": float(np.sqrt(np.mean(err_mm**2))),
                    "med_mm": float(np.median(err_mm)), "p90_mm": float(np.percentile(err_mm, 90)),
                    "max_mm": float(np.max(err_mm)), "rot_med_deg": float(np.median(rot_err)),
                }
                win_recs.append(rec)
                print(f"  win [{a:4d},{b_end:4d}) ({dt_s:4.1f}s, {n_pts:4d}pts, {len(rel_dirs):3d}dirs, {med_px:.2f}px): "
                      f"init={rec['init_mean_mm']:5.1f} -> mean={rec['mean_mm']:5.1f} rms={rec['rms_mm']:5.1f} "
                      f"med={rec['med_mm']:5.1f} p90={rec['p90_mm']:5.1f} max={rec['max_mm']:5.1f} mm | rot={rec['rot_med_deg']:.2f} deg")

            sp = np.linalg.norm(np.diff(p_full, axis=0), axis=1) * 30.0
            n_tele = int((sp > 3.0).sum()); peak_sp = float(sp.max())
            cat = np.concatenate(all_errs); cat_r = np.concatenate(all_rot_errs); cat_i = np.concatenate(all_init_errs)
            arm_rec = {
                "init_mean_mm": float(np.mean(cat_i)),
                "holdout_mean_mm": float(np.mean(cat)),
                "holdout_rms_mm": float(np.sqrt(np.mean(cat**2))),
                "holdout_med_mm": float(np.median(cat)),
                "holdout_p90_mm": float(np.percentile(cat, 90)),
                "holdout_max_mm": float(np.max(cat)),
                "holdout_rot_med_deg": float(np.median(cat_r)),
                "teleports_gt_3mps": n_tele,
                "peak_speed_mps": round(peak_sp, 3),
                "windows": win_recs,
            }
            results[f"{ep}_{grip}"] = arm_rec
            trajs_save[f"{ep}_{grip}_est"] = p_full
            trajs_save[f"{ep}_{grip}_ref"] = p_G_ref
            print(f"  >>> {ep} {grip} ROUTE-E ({args.tag}): init={arm_rec['init_mean_mm']:.1f} -> "
                  f"mean={arm_rec['holdout_mean_mm']:.1f} | RMS={arm_rec['holdout_rms_mm']:.1f} | "
                  f"med={arm_rec['holdout_med_mm']:.1f} | rot={arm_rec['holdout_rot_med_deg']:.2f} deg | tele={n_tele}")

    arms = ["ep1_A", "ep1_B", "ep2_A", "ep2_B"]
    means = [results[k]["holdout_mean_mm"] for k in arms]
    rmss = [results[k]["holdout_rms_mm"] for k in arms]
    meds = [results[k]["holdout_med_mm"] for k in arms]
    inits = [results[k]["init_mean_mm"] for k in arms]
    all_w_means = [w["mean_mm"] for k in arms for w in results[k]["windows"]]
    all_w_rms2 = [w["rms_mm"] ** 2 for k in arms for w in results[k]["windows"]]
    summary = {
        "tag": args.tag,
        "args": vars(args),
        "runtime_s": round(time.time() - t_global0, 1),
        "init_4arm_mean_mm": float(np.mean(inits)),
        "four_arm_mean_mm": float(np.mean(means)),
        "four_arm_rms_mm": float(np.mean(rmss)),
        "four_arm_med_mm": float(np.mean(meds)),
        "pooled_1800_mean_mm": float(np.mean(all_w_means)),
        "pooled_1800_rms_mm": float(np.sqrt(np.mean(all_w_rms2))),
        "wins_lt_20": sum(1 for x in all_w_means if x < 20.0),
        "best_win_mm": float(min(all_w_means)),
        "total_teleports": sum(results[k]["teleports_gt_3mps"] for k in arms),
    }
    results["_summary"] = summary
    print(f"\n================ ROUTE-E ({args.tag}) OVERALL ({summary['runtime_s']}s CPU) ================")
    print(f"  Init 4-arm mean:    {summary['init_4arm_mean_mm']:.1f} mm  ({[round(x, 1) for x in inits]})")
    print(f"  4-arm mean-of-mean: {summary['four_arm_mean_mm']:.2f} mm  ({[round(x, 2) for x in means]})")
    print(f"  Pooled 1,800fr:     {summary['pooled_1800_mean_mm']:.2f} mm  (RMS {summary['pooled_1800_rms_mm']:.2f} mm)")
    print(f"  4-arm true RMS:     {summary['four_arm_rms_mm']:.2f} mm  |  4-arm med: {summary['four_arm_med_mm']:.2f} mm")
    print(f"  Windows < 20 mm:    {summary['wins_lt_20']}/12  |  Best win: {summary['best_win_mm']:.2f} mm  |  Teleports: {summary['total_teleports']}")
    json.dump(results, open(OUT / f"route_e_{args.tag}.json", "w"), indent=2)
    np.savez_compressed(OUT / f"trajs_{args.tag}.npz", **trajs_save)
    print(f"Saved to {OUT / f'route_e_{args.tag}.json'}")


if __name__ == "__main__":
    main()
