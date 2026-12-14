#!/usr/bin/env python3
"""Targeted physical refinement of Route F (Hybrid F7 = 17.85 mm, Pure-CPU P1 = 23.48 mm):
Tests 4 clean physical hypotheses with identical parameters across all 4 arms and 12 windows:
  1. Local flank gravity prior interaction (loc_g=False vs True, wdg=0.5 vs 1.0)
  2. Properly scaled exact Kannala-Brandt fisheye BA (cheir > 0.4, fisheye-scaled triangulation
     thresholds 0.65x, and matched visual-vs-inertial information ratio 0.7x)
  3. Wrist-camera-to-head-cube time offset td_cam = +4.0 ms (strictly non-holdout interpolation,
     readout shifted back -4.0 ms to exact head-cube timestamp t_frames[f])
  4. Pure-CPU (ZERO VGGT, ZERO GPU) with Gyro-KLT + Lever-Arm Preintegration + Progressive Stage-0!
Also checks ps==1-only sensitivity on ep2_B [100,250) (139/150 frames) for winning configs.
"""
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
sys.path.insert(0, str(OUT))
import route_a_wrist_map_pnp as ra
import route_c_local_gyro_ba as rc
import route_d_vggt_gyro_ba as rd
import route_e_spherical_viba as re1
import route_e_v2 as re2
import route_f_precision_viba as rf


def solve_route_f_kb_fixed(tracks, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior, dR_cam_gyro,
                           a_bar_g, B_bar_g, R_gc, sgn, b_a, g_w_win, l_ic, dt, K, D,
                           c_init_150, c_vggt_150=None, vggt_rot_dis_150=None, vggt_step_sigma_m=0.035,
                           proj_mode="pinhole", w_acc_imu=500.0, huber_acc_mps2=2.0,
                           use_rot_grav_jac=True, use_delta_bg=True, cauchy_scale=1.0,
                           progressive_stage0=False, w_dg_sigma=1.0, kb_tri_scale=0.65):
    """Same as rf.solve_route_f, plus proper cheirality check & fisheye-scaled triangulation thresholds for kb_exact."""
    if proj_mode != "kb_exact":
        return rf.solve_route_f(
            tracks, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior, dR_cam_gyro,
            a_bar_g, B_bar_g, R_gc, sgn, b_a, g_w_win, l_ic, dt, K, D,
            c_init_150=c_init_150, c_vggt_150=c_vggt_150, vggt_rot_dis_150=vggt_rot_dis_150,
            vggt_step_sigma_m=vggt_step_sigma_m, proj_mode=proj_mode, w_acc_imu=w_acc_imu,
            huber_acc_mps2=huber_acc_mps2, use_rot_grav_jac=use_rot_grav_jac, use_delta_bg=use_delta_bg,
            cauchy_scale=cauchy_scale, progressive_stage0=progressive_stage0, w_dg_sigma=w_dg_sigma
        )
    # Properly scaled exact Kannala-Brandt Schur VI-BA
    L = b_end - a
    n_win = win_end - win_start
    dt2 = dt * dt
    R_C = R_C_prior[win_start:win_end].copy()
    c = c_known[win_start:win_end].copy()
    c[a - win_start:b_end - win_start] = c_init_150.copy()
    delta_g = np.zeros(3, dtype=np.float64)
    delta_bg = np.zeros(3, dtype=np.float64)

    free_idx = np.full(n_win, -1, dtype=np.int32)
    for i in range(L):
        free_idx[a - win_start + i] = i

    a_bar_w = a_bar_g[win_start:win_end]
    B_bar_w = B_bar_g[win_start:win_end]
    R_gc_T = R_gc.T
    l_ic_cam = R_gc_T @ l_ic

    def triangulate_kb(c_cur, R_cur, max_px_init=12.0, min_z=0.16, max_pts=1500):
        thr = max_px_init * kb_tri_scale
        cand_X, cand_obs, cand_fset = [], [], []
        for tr in tracks:
            valid_o = [o for o in tr if is_anchor[o[0]] or (a <= o[0] < b_end)]
            if len(valid_o) < 3 or not any(a <= o[0] < b_end for o in valid_o):
                continue
            lidx = [o[0] - win_start for o in valid_o]
            cs = c_cur[lidx]
            ds = np.array([R_cur[li] @ o[3] for li, o in zip(lidx, valid_o)])
            if np.degrees(np.arccos(np.clip((ds @ ds.T).min(), -1.0, 1.0))) < 2.0:
                continue
            X = rc.triangulate_track_vec(cs, ds)
            if X is None or not np.all(np.isfinite(X)):
                continue
            good_o = []
            for li, o in zip(lidx, valid_o):
                Xc = R_cur[li].T @ (X - c_cur[li])
                d = np.linalg.norm(Xc)
                if d < min_z or d > 7.0 or Xc[2] < 0.12 or np.dot(Xc / d, o[3]) < 0.4:
                    continue
                uv = ra.project_kb(Xc[None, :], K, D)[0]
                if np.hypot(uv[0] - o[4], uv[1] - o[5]) < thr:
                    good_o.append((li, o[3], o[4], o[5]))
            if len(good_o) < 3:
                continue
            fset = [free_idx[li] for li, _, _, _ in good_o if free_idx[li] >= 0]
            if not fset:
                continue
            cand_X.append(X); cand_obs.append(good_o); cand_fset.append(fset)
        n_cand = len(cand_X)
        if n_cand == 0:
            return np.zeros((0, 3)), np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, 3)), np.zeros((0, 2))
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
        oc, op, oray, ouv = [], [], [], []
        for pid, oi in enumerate(chosen):
            for li, ray, u, v in cand_obs[oi]:
                oc.append(li); op.append(pid); oray.append(ray); ouv.append((u, v))
        return X_arr, np.array(oc, np.int32), np.array(op, np.int32), np.array(oray, np.float64), np.array(ouv, np.float64)

    def add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dbg_cur, dof, w_vel=6.0):
        a0 = a - win_start
        dg_off = L * dof
        dbg_off = L * dof + 3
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
        for t in range(L):
            li = a0 + t
            Rm_g = R_cur[li - 1] @ R_gc_T; Rc_g = R_cur[li] @ R_gc_T; Rp_g = R_cur[li + 1] @ R_gc_T
            v_a = sgn * a_bar_w[li] - B_bar_w[li] @ b_a
            lever_dd = (Rm_g - 2.0 * Rc_g + Rp_g) @ l_ic
            a_w = Rc_g @ v_a + g_w_win + dg_cur
            r = (c_cur[li - 1] - 2.0 * c_cur[li] + c_cur[li + 1]) - lever_dd - a_w * dt2
            rn = np.linalg.norm(r)
            hub = min(1.0, (huber_acc_mps2 * dt2) / max(rn, 1e-12)) if huber_acc_mps2 > 0 else 1.0
            wa2 = (w_acc_imu * w_acc_imu) * hub
            blocks = []
            if t - 1 >= 0: blocks.append(((t - 1) * dof, np.eye(3)))
            blocks.append((t * dof, -2.0 * np.eye(3)))
            if t + 1 < L: blocks.append(((t + 1) * dof, np.eye(3)))
            blocks.append((dg_off, -dt2 * np.eye(3)))
            if dof == 6 and use_rot_grav_jac:
                v_cam = R_gc_T @ (dt2 * v_a - 2.0 * l_ic)
                blocks.append((t * 6 + 3, R_cur[li] @ re1.skew_mat(v_cam)))
                if t - 1 >= 0: blocks.append(((t - 1) * 6 + 3, R_cur[li - 1] @ re1.skew_mat(l_ic_cam)))
                if t + 1 < L: blocks.append(((t + 1) * 6 + 3, R_cur[li + 1] @ re1.skew_mat(l_ic_cam)))
            for s1, J1 in blocks:
                g_aug[s1:s1+3] += wa2 * (J1.T @ r)
                for s2, J2 in blocks:
                    H_aug[s1:s1+3, s2:s2+3] += wa2 * (J1.T @ J2)
        w_dg2 = 1.0 / (w_dg_sigma ** 2)
        H_aug[dg_off:dg_off+3, dg_off:dg_off+3] += w_dg2 * np.eye(3)
        g_aug[dg_off:dg_off+3] += w_dg2 * dg_cur
        if c_vggt_150 is not None and vggt_step_sigma_m is not None and vggt_step_sigma_m > 0:
            c_v_full = np.vstack([c_known[a - 1:a], c_vggt_150, c_known[b_end:b_end + 1]])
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
                    H_aug[si:si+3, si:si+3] += w2 * np.eye(3); g_aug[si:si+3] -= w2 * r
                if 0 <= t2 < L:
                    sj = t2 * dof
                    H_aug[sj:sj+3, sj:sj+3] += w2 * np.eye(3); g_aug[sj:sj+3] += w2 * r
                if 0 <= t < L and 0 <= t2 < L:
                    si, sj = t * dof, t2 * dof
                    H_aug[si:si+3, sj:sj+3] -= w2 * np.eye(3); H_aug[sj:sj+3, si:si+3] -= w2 * np.eye(3)
        if dof == 6:
            w2g = (1.0 / np.radians(0.15)) ** 2
            R_bg = Rot.from_rotvec(-dbg_cur * dt).as_matrix() if use_delta_bg else np.eye(3)
            for step_g in range(-1, L):
                li0, li1 = a0 + step_g, a0 + step_g + 1
                dR_g = dR_cam_gyro[win_start + li0] @ R_bg
                r = Rot.from_matrix((R_cur[li0] @ dR_g).T @ R_cur[li1]).as_rotvec()
                J0 = -dR_g.T
                blocks_g = []
                if 0 <= step_g < L: blocks_g.append((step_g * 6 + 3, J0))
                if 0 <= step_g + 1 < L: blocks_g.append(((step_g + 1) * 6 + 3, np.eye(3)))
                if use_delta_bg: blocks_g.append((dbg_off, dt * np.eye(3)))
                for s1, J1 in blocks_g:
                    g_aug[s1:s1+3] += w2g * (J1.T @ r)
                    for s2, J2 in blocks_g:
                        H_aug[s1:s1+3, s2:s2+3] += w2g * (J1.T @ J2)
            if use_delta_bg:
                w_bg2 = 1.0 / (0.025 ** 2)
                H_aug[dbg_off:dbg_off+3, dbg_off:dbg_off+3] += w_bg2 * np.eye(3)
                g_aug[dbg_off:dbg_off+3] += w_bg2 * dbg_cur

    def run_schur(c_cur, R_cur, dg_cur, dbg_cur, X, oc, op, oray, ouv, dof=3, n_iter=15, cauchy_px=2.0):
        n_pts = len(X)
        if n_pts < 10:
            return c_cur, R_cur, dg_cur, dbg_cur, X, np.inf
        cam_fidx = free_idx[oc]
        is_free_obs = cam_fidx >= 0
        lam = 1e-2; n_c = L * dof
        n_extra = 6 if (dof == 6 and use_delta_bg) else 3
        c_px = cauchy_px * cauchy_scale
        for _ in range(n_iter):
            Rc_obs = R_cur[oc]
            Xc = np.einsum("nji,nj->ni", Rc_obs, X[op] - c_cur[oc])
            d = np.maximum(np.linalg.norm(Xc, axis=1), 0.05)
            cheir = ((Xc / d[:, None]) * oray).sum(1)
            uv_pred, Jp = re2.project_kb_with_jac(Xc, K, D)
            e = uv_pred - ouv
            r2 = e[:, 0] * e[:, 0] + e[:, 1] * e[:, 1]
            w = np.where((d > 0.12) & (Xc[:, 2] > 0.10) & (cheir > 0.4), 1.0 / (1.0 + r2 / (c_px * c_px)), 0.0)
            J_X = np.einsum("mij,mkj->mik", Jp, Rc_obs)
            J_c = -J_X
            wJ_X = w[:, None, None] * J_X
            H_pp = np.zeros((n_pts, 3, 3)); g_p = np.zeros((n_pts, 3))
            np.add.at(H_pp, op, np.einsum("mij,mik->mjk", wJ_X, J_X))
            np.add.at(g_p, op, np.einsum("mij,mi->mj", wJ_X, e))
            H_pp[:, 0, 0] += lam + 1e-4; H_pp[:, 1, 1] += lam + 1e-4; H_pp[:, 2, 2] += lam + 1e-4
            H_pp_inv = np.linalg.inv(H_pp)
            fm = is_free_obs; fc = cam_fidx[fm]; fp = op[fm]; fw = w[fm]; fe = e[fm]; fJX = J_X[fm]
            if dof == 3:
                fJ = J_c[fm]
            else:
                Xcf = Xc[fm]; Jpf = Jp[fm]
                sk = np.zeros((len(Xcf), 3, 3))
                sk[:, 0, 1] = -Xcf[:, 2]; sk[:, 0, 2] = Xcf[:, 1]
                sk[:, 1, 0] = Xcf[:, 2];  sk[:, 1, 2] = -Xcf[:, 0]
                sk[:, 2, 0] = -Xcf[:, 1]; sk[:, 2, 1] = Xcf[:, 0]
                fJ = np.concatenate([J_c[fm], np.einsum("mij,mjk->mik", Jpf, sk)], axis=2)
            wfJ = fw[:, None, None] * fJ
            Hcc = np.zeros((L, dof, dof)); gc = np.zeros((L, dof))
            np.add.at(Hcc, fc, np.einsum("mij,mik->mjk", wfJ, fJ))
            np.add.at(gc, fc, np.einsum("mij,mi->mj", wfJ, fe))
            Hcp_obs = np.einsum("mij,mik->mjk", wfJ, fJX)
            Hcp = np.zeros((n_c, n_pts * 3))
            rb = fc * dof; cb = fp * 3
            for ro in range(dof):
                for co in range(3):
                    np.add.at(Hcp, (rb + ro, cb + co), Hcp_obs[:, ro, co])
            Hcp3 = Hcp.reshape(n_c, n_pts, 3)
            Y3 = np.einsum("kni,nij->knj", Hcp3, H_pp_inv)
            S = Y3.reshape(n_c, n_pts * 3) @ Hcp.T
            rhs_s = np.einsum("kni,ni->k", Y3, g_p)
            H_aug = np.zeros((n_c + n_extra, n_c + n_extra)); g_aug = np.zeros(n_c + n_extra)
            for ci in range(L): H_aug[ci*dof:(ci+1)*dof, ci*dof:(ci+1)*dof] = Hcc[ci]
            g_aug[:n_c] = gc.ravel()
            add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dbg_cur, dof)
            A = H_aug.copy(); A[:n_c, :n_c] -= S; A[np.diag_indices_from(A)] += lam + 1e-3
            b = -g_aug; b[:n_c] += rhs_s
            try:
                dx = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                lam *= 10.0; continue
            dxc = dx[:n_c]; dxdg = dx[n_c:n_c+3]; dxdbg = dx[n_c+3:n_c+6] if n_extra == 6 else np.zeros(3)
            dxp = -np.einsum("nij,nj->ni", H_pp_inv, g_p + (Hcp.T @ dxc).reshape(n_pts, 3))
            dxc2 = dxc.reshape(L, dof)
            dn = np.linalg.norm(dxc2[:, :3], axis=1)
            dxc2[:, :3] *= np.where(dn > 0.08, 0.08 / np.maximum(dn, 1e-9), 1.0)[:, None]
            if dof == 6:
                rn = np.linalg.norm(dxc2[:, 3:6], axis=1)
                dxc2[:, 3:6] *= np.where(rn > 0.05, 0.05 / np.maximum(rn, 1e-9), 1.0)[:, None]
            a0 = a - win_start
            c_cur[a0:a0+L] += dxc2[:, :3]
            if dof == 6:
                for ci in range(L):
                    R_cur[a0+ci] = R_cur[a0+ci] @ Rot.from_rotvec(dxc2[ci, 3:6]).as_matrix()
            dg_cur = dg_cur + np.clip(dxdg, -0.5, 0.5)
            if n_extra == 6:
                dbg_cur = dbg_cur + np.clip(dxdbg, -0.02, 0.02)
            X = X + np.clip(dxp, -0.2, 0.2)
            if np.max(np.abs(dxc2[:, :3])) < 1e-4:
                break
            lam = max(lam * 0.7, 1e-4)
        Xc = np.einsum("nji,nj->ni", R_cur[oc], X[op] - c_cur[oc])
        uvp = ra.project_kb(Xc, K, D)
        return c_cur, R_cur, dg_cur, dbg_cur, X, float(np.median(np.linalg.norm(uvp - ouv, axis=1)))

    if progressive_stage0:
        X, oc, op, oray, ouv = triangulate_kb(c, R_C, max_px_init=45.0, min_z=0.16, max_pts=1500)
        c, R_C, delta_g, delta_bg, X, _ = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, oray, ouv, dof=3, n_iter=15, cauchy_px=7.0)
    X, oc, op, oray, ouv = triangulate_kb(c, R_C, max_px_init=12.0, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, delta_bg, X, _ = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, oray, ouv, dof=3, n_iter=15, cauchy_px=2.5)
    X, oc, op, oray, ouv = triangulate_kb(c, R_C, max_px_init=5.5, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, delta_bg, X, _ = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, oray, ouv, dof=3, n_iter=15, cauchy_px=1.8)
    X, oc, op, oray, ouv = triangulate_kb(c, R_C, max_px_init=4.0, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, delta_bg, X, med_px = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, oray, ouv, dof=6, n_iter=20, cauchy_px=1.3)
    a0 = a - win_start
    return c[a0:a0+L], R_C[a0:a0+L], len(X), len(oc), med_px, delta_g, delta_bg


def shift_nonhold_poses(p_G, R_G, t_frames, non_hold, td_ms):
    """Shift non-holdout anchor poses by +td_ms strictly using contiguous non-holdout segments (ZERO holdout leakage!)."""
    if abs(td_ms) < 1e-6:
        return p_G.copy(), R_G.copy()
    n = len(p_G)
    p_s = p_G.copy()
    R_s = R_G.copy()
    dt_s = td_ms * 1e-3
    # Process each contiguous run of non_hold == True independently!
    edges = np.diff(np.concatenate([[0], non_hold.astype(int), [0]]))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        ts = t_frames[s:e]
        ps = p_G[s:e]
        Rs = R_G[s:e]
        slerp = Slerp(ts, Rot.from_matrix(Rs))
        for k in range(s, e):
            tq = t_frames[k] + dt_s
            if ts[0] <= tq <= ts[-1]:
                p_s[k] = [np.interp(tq, ts, ps[:, ax]) for ax in range(3)]
                R_s[k] = slerp(tq).as_matrix()
            elif tq > ts[-1]:
                # Small linear/rotvec extrapolation strictly from last 2 non-holdout frames (a-2 -> a-1)
                h = ts[-1] - ts[-2]
                alpha = (tq - ts[-1]) / h
                p_s[k] = ps[-1] + alpha * (ps[-1] - ps[-2])
                dR = Rot.from_matrix(Rs[-2].T @ Rs[-1]).as_rotvec()
                R_s[k] = Rs[-1] @ Rot.from_rotvec(alpha * dR).as_matrix()
            else:
                h = ts[1] - ts[0]
                alpha = (ts[0] - tq) / h
                p_s[k] = ps[0] - alpha * (ps[1] - ps[0])
                dR = Rot.from_matrix(Rs[0].T @ Rs[1]).as_rotvec()
                R_s[k] = Rs[0] @ Rot.from_rotvec(-alpha * dR).as_matrix()
    return p_s, R_s


def shift_holdout_readout(p_full, R_full, t_frames, a, b, td_ms):
    """Shift estimated wrist-camera-time trajectory [a-1 .. b] back by -td_ms to exact head-cube timestamps t_frames[a:b]."""
    if abs(td_ms) < 1e-6:
        return p_full[a:b].copy(), R_full[a:b].copy()
    idx = np.arange(a - 1, b + 1)
    t_cam = t_frames[idx] + td_ms * 1e-3
    p_seg = p_full[idx]
    R_seg = R_full[idx]
    t_eval = np.clip(t_frames[a:b], t_cam[0], t_cam[-1])
    p_out = np.column_stack([np.interp(t_eval, t_cam, p_seg[:, ax]) for ax in range(3)])
    R_out = Slerp(t_cam, Rot.from_matrix(R_seg))(t_eval).as_matrix()
    return p_out, R_out


def main():
    t0 = time.time()
    t_all = pq.read_table(ra.PARQUET)
    gAw = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
    gBw = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
    ps_all = np.stack(t_all["pose_source"].to_numpy())
    tgc_d = json.load(open(ORCA / "tgc_sampson.json"))
    Tgc_rig = {
        "A": (np.array(tgc_d["ep1_A"]["R_gc"]), np.array(tgc_d["ep1_A"]["t_gc_mm"]) / 1000.0),
        "B": (np.array(tgc_d["ep1_B"]["R_gc"]), np.array(tgc_d["ep1_B"]["t_gc_mm"]) / 1000.0),
    }

    # Build arm_data for BOTH td_cam=0 and td_cam=+4.0 ms (strictly non-holdout!)
    def build_arm_bundle(td_cam_ms):
        bundle = {}
        for ep, cfg in ra.EP_CFG.items():
            off, n = cfg["off"], cfg["n"]
            hold = np.zeros(n, dtype=bool)
            for a, b in cfg["hold"]: hold[a:b] = True
            t_frames = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")["t_rel_s"].to_numpy()
            for grip, g_all in [("A", gAw), ("B", gBw)]:
                P = g_all[off:off+n]
                p_G_ref = P[:, :3]; R_G_ref = Rot.from_quat(P[:, 3:7]).as_matrix()
                ps_g = ps_all[off:off+n, 0 if grip == "A" else 1]
                non_hold = (~hold) & (ps_g == 1)
                p_G_anc, R_G_anc = shift_nonhold_poses(p_G_ref, R_G_ref, t_frames, non_hold, td_cam_ms)
                K, D = ra.load_calib_640(grip)
                R_gc, t_gc = Tgc_rig[grip]
                _, _, R_rect, _, _ = rd.make_undistort_maps_clean(K, D, ra.MASK_X[grip])
                imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[grip]}.parquet")
                t_imu = imu["t_rel_s"].to_numpy()
                gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
                acc = np.column_stack([imu["accel_x"].to_numpy(), imu["accel_y"].to_numpy(), imu["accel_z"].to_numpy()])

                R_G_or, dR_g_or, td, R_gi, b_g, _ = re1.fit_gyro_robust_and_endpoint_bias(
                    R_G_anc, t_imu, gyro, t_frames, non_hold, cfg["hold"], "orca_gyro")
                dR_c_or = np.einsum("ji,njk,kl->nil", R_gc, dR_g_or, R_gc)
                R_C_or = np.einsum("nij,jk->nik", R_G_or, R_gc)

                dt = float(np.median(np.diff(t_frames)))
                a_bar_g, B_bar_g, _, clip_flag = re1.preintegrate_accel_body_triangular(t_imu, gyro, acc, t_frames, td, b_g, R_gi)
                sgn, b_a, g_w, t_gi, _ = re1.fit_accel_lever_model(p_G_anc, R_G_anc, a_bar_g, B_bar_g, dt, non_hold, clip_flag)
                c_known = p_G_anc + np.einsum("nij,j->ni", R_G_anc, t_gc)
                frames = ra.load_video_gray(grip, off, n)

                win_data = {}
                for a, b in cfg["hold"]:
                    ws, we = max(0, a - 120), min(n, b + 120)
                    tr_gk = rf.build_exact_orca_tracks_uv(frames, ws, we, K, D, ra.MASK_X[grip], R_C_or, gyro_klt_fixed=True, dR_cam_gyro=dR_c_or)
                    gw_loc = rf.fit_local_flank_gravity(p_G_anc, R_G_anc, a_bar_g, B_bar_g, sgn, b_a, t_gi, dt, non_hold, clip_flag, ws, we)
                    if gw_loc is None: gw_loc = g_w.copy()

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
                    tr_5 = [[(o[0], o[4], o[5], o[3], None) for o in t] for t in tr_gk]
                    c_pnp = re2.init_cpu_pnp_smooth(tr_5, a, b, non_hold, c_known, R_C_or, K, D)
                    win_data[(a, b)] = dict(ws=ws, we=we, tr_gk=tr_gk, gw_loc=gw_loc, cv_or=cv_or, vd_or=vd_or, c_pnp=c_pnp)
                bundle[(ep, grip)] = dict(
                    cfg=cfg, n=n, t_frames=t_frames, ps_g=ps_g, hold=hold, non_hold=non_hold,
                    p_G_ref=p_G_ref, R_G_ref=R_G_ref, p_G_anc=p_G_anc, R_G_anc=R_G_anc,
                    K=K, D=D, R_gc=R_gc, t_gc=t_gc, c_known=c_known, dt=dt,
                    a_bar_g=a_bar_g, B_bar_g=B_bar_g, sgn=sgn, b_a=b_a, g_w=g_w, t_gi=t_gi,
                    dR_c_or=dR_c_or, R_C_or=R_C_or, win_data=win_data, td_cam_ms=td_cam_ms,
                )
        return bundle

    b0 = build_arm_bundle(0.0)
    b4 = build_arm_bundle(4.0)
    print(f"Built td=0 and td=+4ms bundles in {time.time() - t0:.1f}s!", flush=True)

    EXPS = [
        # Hybrid refinements from F7 = 17.85 mm
        ("R0_F7_baseline",       dict(b="b0", vggt=True,  proj="pinhole",  loc_g=True,  w_acc=500.0, hub=2.0, vsig=0.035, wdg=0.5, c_s=1.0,  st0=False, kb_ts=0.65)),
        ("R1_F7_no_loc_g",       dict(b="b0", vggt=True,  proj="pinhole",  loc_g=False, w_acc=500.0, hub=2.0, vsig=0.035, wdg=1.0, c_s=1.0,  st0=False, kb_ts=0.65)),
        ("R2_F7_locg_wdg1",      dict(b="b0", vggt=True,  proj="pinhole",  loc_g=True,  w_acc=500.0, hub=2.0, vsig=0.035, wdg=1.0, c_s=1.0,  st0=False, kb_ts=0.65)),
        ("R3_F7_tdcam4_nolocg",  dict(b="b4", vggt=True,  proj="pinhole",  loc_g=False, w_acc=500.0, hub=2.0, vsig=0.035, wdg=1.0, c_s=1.0,  st0=False, kb_ts=0.65)),
        ("R4_F7_tdcam4_locg",    dict(b="b4", vggt=True,  proj="pinhole",  loc_g=True,  w_acc=500.0, hub=2.0, vsig=0.035, wdg=0.5, c_s=1.0,  st0=False, kb_ts=0.65)),
        ("R5_F7_w600_nolocg",    dict(b="b0", vggt=True,  proj="pinhole",  loc_g=False, w_acc=600.0, hub=2.0, vsig=0.035, wdg=1.0, c_s=1.0,  st0=False, kb_ts=0.65)),
        ("R6_F7_vsig028_nolocg", dict(b="b0", vggt=True,  proj="pinhole",  loc_g=False, w_acc=500.0, hub=2.0, vsig=0.028, wdg=1.0, c_s=1.0,  st0=False, kb_ts=0.65)),
        ("R7_kb_scaled_gk",      dict(b="b0", vggt=True,  proj="kb_exact", loc_g=False, w_acc=350.0, hub=2.0, vsig=0.050, wdg=1.0, c_s=0.70, st0=False, kb_ts=0.65)),
        # Pure-CPU refinements (ZERO VGGT, ZERO GPU!)
        ("C1_cpu_gk_pin_w500",   dict(b="b0", vggt=False, proj="pinhole",  loc_g=False, w_acc=500.0, hub=2.0, vsig=0.0,   wdg=1.0, c_s=1.0,  st0=True,  kb_ts=0.65)),
        ("C2_cpu_gk_pin_w700",   dict(b="b0", vggt=False, proj="pinhole",  loc_g=False, w_acc=700.0, hub=2.0, vsig=0.0,   wdg=1.0, c_s=1.0,  st0=True,  kb_ts=0.65)),
        ("C3_cpu_gk_kb_scaled",  dict(b="b0", vggt=False, proj="kb_exact", loc_g=False, w_acc=350.0, hub=2.0, vsig=0.0,   wdg=1.0, c_s=0.70, st0=True,  kb_ts=0.65)),
        ("C4_cpu_gk_tdcam4",     dict(b="b4", vggt=False, proj="pinhole",  loc_g=False, w_acc=500.0, hub=2.0, vsig=0.0,   wdg=1.0, c_s=1.0,  st0=True,  kb_ts=0.65)),
    ]

    all_res = {}
    best_hyb = (999.0, None, None)
    best_cpu = (999.0, None, None)
    print(f"\n{'Experiment':22s} | {'ep1A':>6s} {'ep1B':>6s} {'ep2A':>6s} {'ep2B':>6s} | {'4-Arm':>6s} {'Pool':>6s} {'RMS':>6s} {'Med':>6s} | {'<20':>4s} {'Best':>5s} {'Tele':>4s} {'t(s)':>5s}")
    print("-" * 108)

    for name, cf in EXPS:
        te0 = time.time()
        bun = b4 if cf["b"] == "b4" else b0
        arm_means, arm_rmss, arm_meds, all_w, all_w_rms2 = [], [], [], [], []
        arm_means_ps1 = []
        tele_tot = 0
        per_arm = {}
        trajs_cur = {}
        for ep in ["ep1", "ep2"]:
            for grip in ["A", "B"]:
                d = bun[(ep, grip)]
                p_full_cam = d["p_G_anc"].copy()
                R_full_cam = d["R_G_anc"].copy()
                p_full_eval = d["p_G_ref"].copy()
                errs, errs_ps1, rot_errs, w_recs = [], [], [], []
                for a, b in d["cfg"]["hold"]:
                    wd = d["win_data"][(a, b)]
                    cv = wd["cv_or"] if cf["vggt"] else None
                    vd = wd["vd_or"] if cf["vggt"] else None
                    c_init = cv if cf["vggt"] else wd["c_pnp"]
                    l_ic = d["t_gc"] - d["t_gi"]
                    gw_use = wd["gw_loc"] if cf["loc_g"] else d["g_w"]
                    c_opt, R_C_opt, n_pts, n_obs, med_px, dg, dbg = solve_route_f_kb_fixed(
                        wd["tr_gk"], a, b, wd["ws"], wd["we"], d["non_hold"], d["c_known"], d["R_C_or"], d["dR_c_or"],
                        d["a_bar_g"], d["B_bar_g"], d["R_gc"], d["sgn"], d["b_a"], gw_use, l_ic, d["dt"],
                        d["K"], d["D"], c_init_150=c_init, c_vggt_150=cv, vggt_rot_dis_150=vd,
                        vggt_step_sigma_m=cf["vsig"], proj_mode=cf["proj"], w_acc_imu=cf["w_acc"],
                        huber_acc_mps2=cf["hub"], use_rot_grav_jac=True, use_delta_bg=True,
                        cauchy_scale=cf["c_s"], progressive_stage0=cf["st0"], w_dg_sigma=cf["wdg"],
                        kb_tri_scale=cf["kb_ts"]
                    )
                    R_G_opt = np.einsum("nij,kj->nik", R_C_opt, d["R_gc"])
                    p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, d["t_gc"])
                    p_full_cam[a:b] = p_G_opt
                    R_full_cam[a:b] = R_G_opt
                    p_eval, R_eval = shift_holdout_readout(p_full_cam, R_full_cam, d["t_frames"], a, b, d["td_cam_ms"])
                    p_full_eval[a:b] = p_eval
                    e_mm = np.linalg.norm(p_eval - d["p_G_ref"][a:b], axis=1) * 1000.0
                    dR = R_eval.swapaxes(1, 2) @ d["R_G_ref"][a:b]
                    r_deg = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
                    errs.append(e_mm); rot_errs.append(r_deg)
                    ps1_w = d["ps_g"][a:b] == 1
                    errs_ps1.append(e_mm[ps1_w])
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
                trajs_cur[f"{ep}_{grip}_est"] = p_full_eval
                trajs_cur[f"{ep}_{grip}_ref"] = d["p_G_ref"]
        m4 = float(np.mean(arm_means)); mp = float(np.mean(all_w)); rms4 = float(np.mean(arm_rmss)); med4 = float(np.mean(arm_meds))
        nlt = sum(1 for x in all_w if x < 20.0); bestw = min(all_w); dt_e = time.time() - te0
        print(f"{name:22s} | {arm_means[0]:6.2f} {arm_means[1]:6.2f} {arm_means[2]:6.2f} {arm_means[3]:6.2f} | "
              f"{m4:6.2f} {mp:6.2f} {rms4:6.2f} {med4:6.2f} | {nlt:2d}/12 {bestw:5.1f} {tele_tot:4d} {dt_e:5.1f}", flush=True)
        all_res[name] = {
            "cfg": cf, "4arm_mean_mm": round(m4, 2), "4arm_mean_ps1_mm": round(float(np.mean(arm_means_ps1)), 2),
            "pooled_mean_mm": round(mp, 2), "pooled_rms_mm": round(float(np.sqrt(np.mean(all_w_rms2))), 2),
            "4arm_rms_mm": round(rms4, 2), "4arm_med_mm": round(med4, 2),
            "wins_lt_20": nlt, "best_win_mm": round(bestw, 2), "teleports": tele_tot,
            "arms": per_arm,
        }
        if cf["vggt"] and m4 < best_hyb[0]:
            best_hyb = (m4, name, trajs_cur)
        if (not cf["vggt"]) and m4 < best_cpu[0]:
            best_cpu = (m4, name, trajs_cur)

    json.dump(all_res, open(OUT / "route_f_refine_results.json", "w"), indent=2)
    if best_hyb[2] is not None:
        np.savez_compressed(OUT / "trajs_refine_hyb.npz", **best_hyb[2])
        print(f"\nBEST REFINED HYBRID: {best_hyb[1]} -> {best_hyb[0]:.2f} mm")
    if best_cpu[2] is not None:
        np.savez_compressed(OUT / "trajs_refine_cpu.npz", **best_cpu[2])
        print(f"BEST REFINED PURE-CPU: {best_cpu[1]} -> {best_cpu[0]:.2f} mm")


if __name__ == "__main__":
    main()
