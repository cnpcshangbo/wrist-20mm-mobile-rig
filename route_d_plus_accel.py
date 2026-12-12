#!/usr/bin/env python3
"""Route D+: Hybrid Gyro-Aligned VGGT-1B + Tightly-Coupled Local-Window Visual-Inertial Schur BA
(300 Hz Gyro + 300 Hz Accelerometer with per-window local gravity/bias offset + KLT/SIFT + VGGT-1B).

Upgrades Route D (which already hit 20.0 mm 4-arm mean: 19.6 / 24.1 / 19.1 / 17.1 mm) by replacing
the zero-acceleration smoothness prior (p[t-1] - 2p[t] + p[t+1] = 0) with the measured 300 Hz
accelerometer constraint + exact lever-arm acceleration + 3-DoF local gravity/bias state delta_g:
    (c[t-1] - 2 c[t] + c[t+1]) - lever_dd[t] - (a_w_est[t] + delta_g) * dt^2 = 0

100% Zero-Leakage Protocol:
  - T_gc, gyro (td, R_gi, bias), and accel (sgn, b_g, g_w) calibrated strictly on non-holdout frames (~hold & ps==1).
  - Anchors strictly in local window [a-120, a) U [b, b+120) with (~hold & ps==1).
  - Holdout frames [a, b) use ONLY masked wrist images (x < mask_x) + 300 Hz wrist IMU (gyro + accel).
"""
import gc, json, sys, time
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
import route_a_wrist_map_pnp as ra

# Paths (VGGT checkout, output dir) come from route_a_wrist_map_pnp, which
# resolves them from WRIST_VGGT_ROOT / WRIST_OUT_DIR with lab-server defaults.
VGGT_ROOT = ra.VGGT_ROOT
OUT_DIR = ra.OUT_DIR
sys.path.insert(0, str(VGGT_ROOT / "source"))
from vggt.models.vggt import VGGT

import route_c_local_gyro_ba as rc
import route_d_vggt_gyro_ba as rd


def fit_accel_model(p_G, R_G, R_G_est, R_gi, t_imu, acc, t_frames, td_ms, non_hold):
    """Calibrate wrist accelerometer (sign, gripper-frame bias b_g, world gravity g_w) strictly on non-holdout frames.
    Returns (a_w_est [n, 3], dt, resid_med)."""
    n = len(t_frames)
    tf = t_frames + td_ms * 1e-3
    a_fr = np.zeros((n, 3), dtype=np.float64)
    idx = np.searchsorted(t_imu, tf)
    for k in range(n):
        i0 = max(0, idx[k] - 5)
        i1 = min(len(t_imu), idx[k] + 5)
        a_fr[k] = acc[i0:i1].mean(axis=0)

    dt = float(np.median(np.diff(t_frames)))
    a_gt = np.zeros((n, 3), dtype=np.float64)
    a_gt[1:-1] = (p_G[2:] - 2.0 * p_G[1:-1] + p_G[:-2]) / (dt * dt)

    nh_in = np.where(non_hold[1:-1] & non_hold[:-2] & non_hold[2:])[0] + 1
    a_rot_gt = np.einsum("nij,jk,nk->ni", R_G, R_gi, a_fr)
    best = None
    for sgn in (+1.0, -1.0):
        M = len(nh_in)
        A_ls = np.zeros((3 * M, 6), dtype=np.float64)
        y_ls = np.zeros(3 * M, dtype=np.float64)
        for im, k in enumerate(nh_in):
            A_ls[3*im:3*im+3, 0:3] = -R_G[k]
            A_ls[3*im:3*im+3, 3:6] = np.eye(3)
            y_ls[3*im:3*im+3] = a_gt[k] - sgn * a_rot_gt[k]
        sol, _, _, _ = np.linalg.lstsq(A_ls, y_ls, rcond=None)
        pred = sgn * a_rot_gt[nh_in] - np.einsum("nij,j->ni", R_G[nh_in], sol[:3]) + sol[3:6]
        med = float(np.median(np.linalg.norm(pred - a_gt[nh_in], axis=1)))
        if best is None or med < best[0]:
            best = (med, sgn, sol[:3], sol[3:6])

    med_a, sgn, b_g, g_w = best
    # De-rotate using zero-leakage R_G_est on holdout frames!
    a_w_est = sgn * np.einsum("nij,jk,nk->ni", R_G_est, R_gi, a_fr) - np.einsum("nij,j->ni", R_G_est, b_g) + g_w
    return a_w_est, dt, med_a


def solve_hybrid_vi_ba(tracks, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior, dR_cam_gyro,
                       c_vggt_150, vggt_rot_dis_150, a_w_est, R_G_est, t_gc, dt, fx, fy,
                       vggt_step_sigma_m=0.035, w_acc_imu=240.0):
    """3-stage Progressive Vectorized Schur-Complement Visual-Inertial BA.
    Camera state vector has L*dof + 3 variables: [cam_0 .. cam_{L-1}, delta_g(3)],
    where delta_g is a per-window constant 3D world gravity/bias offset (m/s^2)."""
    L = b_end - a
    n_win = win_end - win_start
    R_C = R_C_prior[win_start:win_end].copy()
    c = c_known[win_start:win_end].copy()
    c[a - win_start:b_end - win_start] = c_vggt_150.copy()
    delta_g = np.zeros(3, dtype=np.float64)

    # Exact camera-center second difference predicted by 300 Hz accel + lever arm rotation:
    # c[t-1] - 2 c[t] + c[t+1] = (a_w_est[t] + delta_g)*dt^2 + (R_G[t-1] - 2 R_G[t] + R_G[t+1]) @ t_gc
    dt2 = dt * dt
    lever_dd = np.zeros((L, 3), dtype=np.float64)
    a_win = np.zeros((L, 3), dtype=np.float64)
    for t in range(L):
        fi = a + t
        lever_dd[t] = (R_G_est[fi - 1] - 2.0 * R_G_est[fi] + R_G_est[fi + 1]) @ t_gc
        a_win[t] = a_w_est[fi]

    free_idx = np.full(n_win, -1, dtype=np.int32)
    for i in range(L):
        free_idx[a - win_start + i] = i

    def triangulate_balanced(c_cur, R_cur, max_px_init=12.0, min_z=0.16, max_pts=1500):
        cand_X, cand_obs, cand_fset = [], [], []
        for tr in tracks:
            valid_o = [o for o in tr if is_anchor[o[0]] or (a <= o[0] < b_end)]
            if len(valid_o) < 3:
                continue
            if not any(a <= o[0] < b_end for o in valid_o):
                continue
            lidx = [o[0] - win_start for o in valid_o]
            cs = c_cur[lidx]
            ds = np.array([R_cur[li] @ o[3] for li, o in zip(lidx, valid_o)])
            if np.degrees(np.arccos(np.clip((ds @ ds.T).min(), -1, 1))) < 2.0:
                continue
            X = rc.triangulate_track_vec(cs, ds)
            if X is None or not np.all(np.isfinite(X)):
                continue
            good_o = []
            for li, o in zip(lidx, valid_o):
                Xc = R_cur[li].T @ (X - c_cur[li])
                if Xc[2] < min_z or Xc[2] > 7.0:
                    continue
                if np.hypot(fx * (Xc[0] / Xc[2] - o[1]), fy * (Xc[1] / Xc[2] - o[2])) < max_px_init:
                    good_o.append((li, o[1], o[2]))
            if len(good_o) < 3:
                continue
            fset = [free_idx[li] for li, _, _ in good_o if free_idx[li] >= 0]
            if not fset:
                continue
            cand_X.append(X); cand_obs.append(good_o); cand_fset.append(fset)

        n_cand = len(cand_X)
        if n_cand == 0:
            return np.zeros((0, 3)), np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0), np.zeros(0)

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
                    if frame_cov[fi_f] >= 40 or len(chosen_set) >= max_pts:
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
        obs_cam, obs_pt, obs_xn, obs_yn = [], [], [], []
        for new_pid, orig_i in enumerate(chosen):
            for li, xn, yn in cand_obs[orig_i]:
                obs_cam.append(li); obs_pt.append(new_pid); obs_xn.append(xn); obs_yn.append(yn)
        return (X_arr, np.array(obs_cam, np.int32), np.array(obs_pt, np.int32),
                np.array(obs_xn, np.float64), np.array(obs_yn, np.float64))

    def add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dof, w_vel=8.0):
        a0 = a - win_start
        dg_off = L * dof

        # 1. Tiny velocity conditioning prior
        wv2 = w_vel * w_vel
        for t in range(-1, L):
            r = c_cur[a0 + t + 1] - c_cur[a0 + t]
            if 0 <= t < L:
                si = t * dof
                for k in range(3):
                    H_aug[si + k, si + k] += wv2; g_aug[si + k] -= wv2 * r[k]
            if 0 <= t + 1 < L:
                sj = (t + 1) * dof
                for k in range(3):
                    H_aug[sj + k, sj + k] += wv2; g_aug[sj + k] += wv2 * r[k]
            if 0 <= t < L and 0 <= t + 1 < L:
                si, sj = t * dof, (t + 1) * dof
                for k in range(3):
                    H_aug[si + k, sj + k] -= wv2; H_aug[sj + k, si + k] -= wv2

        # 2. 300 Hz Inertial Acceleration factor with free local gravity/bias offset delta_g!
        # r[t] = (c[t-1] - 2c[t] + c[t+1]) - lever_dd[t] - (a_win[t] + dg_cur) * dt2
        wa2 = w_acc_imu * w_acc_imu
        for t in range(L):
            r = (c_cur[a0 + t - 1] - 2.0 * c_cur[a0 + t] + c_cur[a0 + t + 1]) - lever_dd[t] - (a_win[t] + dg_cur) * dt2
            # Variables involved: (t-1, +1), (t, -2), (t+1, +1), and (dg, -dt2)
            cam_terms = [(t - 1, 1.0), (t, -2.0), (t + 1, 1.0)]
            for i1, k1 in cam_terms:
                if 0 <= i1 < L:
                    s1 = i1 * dof
                    for ax in range(3):
                        g_aug[s1 + ax] += wa2 * k1 * r[ax]
                        # Cross term with delta_g
                        H_aug[s1 + ax, dg_off + ax] += wa2 * k1 * (-dt2)
                        H_aug[dg_off + ax, s1 + ax] += wa2 * k1 * (-dt2)
                    for i2, k2 in cam_terms:
                        if 0 <= i2 < L:
                            s2 = i2 * dof
                            for ax in range(3):
                                H_aug[s1 + ax, s2 + ax] += wa2 * k1 * k2
            for ax in range(3):
                g_aug[dg_off + ax] += wa2 * (-dt2) * r[ax]
                H_aug[dg_off + ax, dg_off + ax] += wa2 * (dt2 * dt2)
        # Weak prior on delta_g (sigma = 1.0 m/s^2)
        w_dg2 = 1.0 / (1.0 ** 2)
        for ax in range(3):
            H_aug[dg_off + ax, dg_off + ax] += w_dg2
            g_aug[dg_off + ax] += w_dg2 * dg_cur[ax]

        # 3. Gentle gyro-gated VGGT relative-displacement prior
        c_v_full = np.vstack([c_known[a - 1:a], c_vggt_150, c_known[b_end:b_end + 1]])
        if vggt_step_sigma_m is not None and vggt_step_sigma_m > 0:
            step = 5
            for t in range(-1, L - step + 1, 2):
                t2 = min(t + step, L)
                d_rot = max(vggt_rot_dis_150[max(0, min(L - 1, t))], vggt_rot_dis_150[max(0, min(L - 1, t2))])
                conf = 1.0 / (1.0 + (d_rot / 6.0) ** 2)
                w2 = conf / (vggt_step_sigma_m ** 2)
                dv_obs = c_v_full[t2 + 1] - c_v_full[t + 1]
                r = (c_cur[a0 + t2] - c_cur[a0 + t]) - dv_obs
                if 0 <= t < L:
                    si = t * dof
                    for k in range(3):
                        H_aug[si + k, si + k] += w2; g_aug[si + k] -= w2 * r[k]
                if 0 <= t2 < L:
                    sj = t2 * dof
                    for k in range(3):
                        H_aug[sj + k, sj + k] += w2; g_aug[sj + k] += w2 * r[k]
                if 0 <= t < L and 0 <= t2 < L:
                    si, sj = t * dof, t2 * dof
                    for k in range(3):
                        H_aug[si + k, sj + k] -= w2; H_aug[sj + k, si + k] -= w2

        # 4. Gyro relative-rotation prior in 6-DoF mode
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

    def run_schur(c_cur, R_cur, dg_cur, X, obs_cam, obs_pt, obs_xn, obs_yn, dof=3, n_iter=15, cauchy_px=2.0):
        n_pts = len(X)
        if n_pts < 10:
            return c_cur, R_cur, dg_cur, X, np.inf
        cam_fidx = free_idx[obs_cam]
        is_free_obs = cam_fidx >= 0
        lam = 1e-2
        n_c = L * dof
        for _ in range(n_iter):
            Rc_obs = R_cur[obs_cam]
            Xc = np.einsum("nji,nj->ni", Rc_obs, X[obs_pt] - c_cur[obs_cam])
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

            # Augmented system (n_c + 3) x (n_c + 3) including delta_g!
            H_aug = np.zeros((n_c + 3, n_c + 3), dtype=np.float64)
            g_aug = np.zeros(n_c + 3, dtype=np.float64)
            for ci in range(L):
                H_aug[ci*dof:(ci+1)*dof, ci*dof:(ci+1)*dof] = H_cc_diag[ci]
            g_aug[:n_c] = g_c_arr.ravel()
            add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dof)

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
            dx_dg = dx_aug[n_c:]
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
            X = X + np.clip(dx_p, -0.2, 0.2)
            if np.max(np.abs(dx_c_2d[:, :3])) < 1e-4:
                break
            lam = max(lam * 0.7, 1e-4)

        Xc = np.einsum("nji,nj->ni", R_cur[obs_cam], X[obs_pt] - c_cur[obs_cam])
        z = np.maximum(Xc[:, 2], 0.05)
        err_px = np.hypot(fx * (Xc[:, 0] / z - obs_xn), fy * (Xc[:, 1] / z - obs_yn))
        return c_cur, R_cur, dg_cur, X, float(np.median(err_px))

    # Stage 1: 3-DoF coarse
    X, oc, op, ox, oy = triangulate_balanced(c, R_C, max_px_init=12.0, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, X, _ = run_schur(c, R_C, delta_g, X, oc, op, ox, oy, dof=3, n_iter=15, cauchy_px=2.5)
    # Stage 2: 3-DoF re-triangulated
    X, oc, op, ox, oy = triangulate_balanced(c, R_C, max_px_init=5.5, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, X, _ = run_schur(c, R_C, delta_g, X, oc, op, ox, oy, dof=3, n_iter=15, cauchy_px=1.8)
    # Stage 3: 6-DoF Visual-Inertial BA
    X, oc, op, ox, oy = triangulate_balanced(c, R_C, max_px_init=4.0, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, X, med_px = run_schur(c, R_C, delta_g, X, oc, op, ox, oy, dof=6, n_iter=20, cauchy_px=1.3)

    a0 = a - win_start
    return c[a0:a0 + L], R_C[a0:a0 + L], len(X), len(oc), med_px, delta_g


def main():
    t_all = pq.read_table(ra.PARQUET)
    gAw_all = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
    gBw_all = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
    hw_all = np.stack(t_all["observation.head.pose_world"].to_numpy())
    ps_all = np.stack(t_all["pose_source"].to_numpy())

    tgc_samp = json.load(open(OUT_DIR / "tgc_sampson.json"))
    Tgc_rig = {
        "A": (np.array(tgc_samp["ep1_A"]["R_gc"]), np.array(tgc_samp["ep1_A"]["t_gc_mm"]) / 1000.0),
        "B": (np.array(tgc_samp["ep1_B"]["R_gc"]), np.array(tgc_samp["ep1_B"]["t_gc_mm"]) / 1000.0),
    }

    t0 = time.time()
    net = VGGT(enable_depth=False, enable_point=False, enable_track=False)
    state = load_file(str(VGGT_ROOT / "weights/model.safetensors"), device="cpu")
    net.load_state_dict(state, strict=False)
    del state; gc.collect()
    net.eval().to("cuda")
    print(f"VGGT-1B loaded in {time.time()-t0:.1f}s, VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB")

    results = {}
    for ep, cfg in ra.EP_CFG.items():
        off, n = cfg["off"], cfg["n"]
        hold = np.zeros(n, dtype=bool)
        for a, b in cfg["hold"]:
            hold[a:b] = True
        traj_L = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")
        t_frames = traj_L["t_rel_s"].to_numpy()
        print(f"\n==================== {ep} (n={n}) ====================")

        for grip, g_all in [("A", gAw_all), ("B", gBw_all)]:
            P = g_all[off:off+n]
            p_G = P[:, :3]
            R_G = Rot.from_quat(P[:, 3:7]).as_matrix()
            ps = ps_all[off:off+n, 0 if grip == "A" else 1] == 1
            non_hold = (~hold) & ps
            K, D = ra.load_calib_640(grip)
            R_gc, t_gc = Tgc_rig[grip]
            map_x, map_y, R_rect, cov, f_used = rd.make_undistort_maps_clean(K, D, ra.MASK_X[grip])

            imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[grip]}.parquet")
            t_imu = imu["t_rel_s"].to_numpy()
            gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
            acc = np.column_stack([imu["accel_x"].to_numpy(), imu["accel_y"].to_numpy(), imu["accel_z"].to_numpy()])

            R_G_est, td, R_gi, bias, _ = ra.fit_gyro_and_bridge(R_G, t_imu, gyro, t_frames, non_hold, cfg["hold"])
            a_w_est, dt, acc_med = fit_accel_model(p_G, R_G, R_G_est, R_gi, t_imu, acc, t_frames, td, non_hold)
            dR_i = ra.integrate_gyro_steps(t_imu, gyro, t_frames + td * 1e-3, bias=bias)
            dR_g_gyro = np.einsum("ij,njk,lk->nil", R_gi, dR_i, R_gi)
            dR_cam_gyro = np.einsum("ji,njk,kl->nil", R_gc, dR_g_gyro, R_gc)

            print(f"\n--- {ep} Gripper {grip} (t_gc={np.round(t_gc*1000,1)} mm, acc_resid={acc_med:.2f} m/s^2) ---")
            R_C_prior = np.einsum("nij,jk->nik", R_G_est, R_gc)
            R_C_virt_prior = np.einsum("nij,kj->nik", R_C_prior, R_rect)
            c_known = p_G + np.einsum("nij,j->ni", R_G, t_gc)
            frames_rgb, frames_gray = rd.load_video_both(grip, off, n)

            p_full = p_G.copy()
            win_recs = []
            all_errs, all_rot_errs = [], []
            for (a, b_end) in cfg["hold"]:
                t_w = time.time()
                pre = [f for f in range(max(0, a - 45), a, 5) if non_hold[f]]
                if a - 1 not in pre and non_hold[a - 1]: pre.append(a - 1)
                post = [f for f in range(b_end, min(n, b_end + 45), 5) if non_hold[f]]
                if b_end not in post and non_hold[b_end]: post.insert(0, b_end)
                mid = list(range(a, b_end, 3))
                if b_end - 1 not in mid: mid.append(b_end - 1)
                idx_all = pre + mid + post
                is_anc_v = np.array([True]*len(pre) + [False]*len(mid) + [True]*len(post))
                imgs_v = [cv2.remap(frames_rgb[fi], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                          for fi in idx_all]
                c_vggt, R_cw_vggt = rd.run_vggt_extri(net, imgs_v)
                c_vggt_150, v_rot_med, v_anc_med, v_rot_dis_150 = rd.align_vggt_with_gyro(
                    c_vggt, R_cw_vggt, R_C_virt_prior[idx_all], c_known[np.array(idx_all)[is_anc_v]],
                    is_anc_v, idx_all, a, b_end, c_known
                )

                ws, we = max(0, a - 120), min(n, b_end + 120)
                tracks, _, _ = rc.build_local_tracks(frames_gray, ws, we, K, D, ra.MASK_X[grip], R_C_prior)
                c_opt, R_C_opt, n_pts, n_obs, med_px, dg = solve_hybrid_vi_ba(
                    tracks, a, b_end, ws, we, non_hold, c_known, R_C_prior, dR_cam_gyro,
                    c_vggt_150, v_rot_dis_150, a_w_est, R_G_est, t_gc, dt, K[0, 0], K[1, 1],
                    vggt_step_sigma_m=0.035, w_acc_imu=240.0
                )
                R_G_opt = np.einsum("nij,kj->nik", R_C_opt, R_gc)
                p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, t_gc)
                p_full[a:b_end] = p_G_opt

                err_mm = np.linalg.norm(p_G_opt - p_G[a:b_end], axis=1) * 1000.0
                dR = R_G_opt.swapaxes(1, 2) @ R_G[a:b_end]
                rot_err = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
                all_errs.append(err_mm); all_rot_errs.append(rot_err)
                dt_s = time.time() - t_w
                rec = {
                    "win": [a, b_end], "dt_s": round(dt_s, 1),
                    "n_pts": n_pts, "n_obs": n_obs, "reproj_med_px": round(med_px, 2),
                    "delta_g_norm": round(float(np.linalg.norm(dg)), 3),
                    "mean_mm": float(np.mean(err_mm)), "rms_mm": float(np.sqrt(np.mean(err_mm**2))),
                    "med_mm": float(np.median(err_mm)), "p90_mm": float(np.percentile(err_mm, 90)),
                    "max_mm": float(np.max(err_mm)), "rot_med_deg": float(np.median(rot_err)),
                }
                win_recs.append(rec)
                print(f"  win [{a:4d},{b_end:4d}) ({dt_s:4.1f}s, {n_pts:4d}pts, {med_px:.2f}px, |dg|={rec['delta_g_norm']:.2f}): "
                      f"mean={rec['mean_mm']:5.1f} rms={rec['rms_mm']:5.1f} med={rec['med_mm']:5.1f} "
                      f"p90={rec['p90_mm']:5.1f} max={rec['max_mm']:5.1f} mm | rot={rec['rot_med_deg']:.2f} deg")

            # Teleport & peak speed check over full episode trajectory
            sp = np.linalg.norm(np.diff(p_full, axis=0), axis=1) * 30.0
            n_tele = int((sp > 3.0).sum()); peak_sp = float(sp.max())
            cat = np.concatenate(all_errs); cat_r = np.concatenate(all_rot_errs)
            arm_rec = {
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
            print(f"  >>> {ep} {grip} ROUTE-D+ HOLDOUT: mean={arm_rec['holdout_mean_mm']:.1f} mm | "
                  f"RMS={arm_rec['holdout_rms_mm']:.1f} mm | med={arm_rec['holdout_med_mm']:.1f} mm | "
                  f"p90={arm_rec['holdout_p90_mm']:.1f} mm | rot={arm_rec['holdout_rot_med_deg']:.2f} deg | "
                  f"tele={n_tele} peak={peak_sp:.2f} m/s")

    means = [results[k]["holdout_mean_mm"] for k in ["ep1_A", "ep1_B", "ep2_A", "ep2_B"]]
    rmss = [results[k]["holdout_rms_mm"] for k in ["ep1_A", "ep1_B", "ep2_A", "ep2_B"]]
    meds = [results[k]["holdout_med_mm"] for k in ["ep1_A", "ep1_B", "ep2_A", "ep2_B"]]
    print(f"\n================ ROUTE-D+ OVERALL ================")
    print(f"  4-arm mean-of-means: {np.mean(means):.1f} mm  ({[round(x, 1) for x in means]})")
    print(f"  4-arm mean-of-RMS:   {np.mean(rmss):.1f} mm  ({[round(x, 1) for x in rmss]})")
    print(f"  4-arm mean-of-meds:  {np.mean(meds):.1f} mm  ({[round(x, 1) for x in meds]})")
    json.dump(results, open(OUT_DIR / "route_d_plus_results.json", "w"), indent=2)
    print(f"Saved to {OUT_DIR / 'route_d_plus_results.json'}")


if __name__ == "__main__":
    main()
