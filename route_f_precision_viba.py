#!/usr/bin/env python3
"""Route F: Precision Visual-Inertial Schur BA starting from EXACT 18.60 mm Route D+ (zero border-crop drift)
and EXACT 24.80 mm Route C-v1 (pure CPU), stacking ONLY verified physical upgrades:
  - Forster triangular-kernel IMU preintegration + IMU lever arm t_gi (l_ic = t_gc - t_gi)
  - Local +/-4s non-holdout flank gravity calibration g_w_local (cancels Hw's 3.75 deg = 0.64 m/s^2 episode tilt!)
  - Exact rotation-coupled gravity Jacobian + 3-DoF free local gyro bias delta_bg in 6-DoF BA
  - Exact Kannala-Brandt fisheye pixel projection BA (vs pinhole)
  - Fixed forward+inverse gyro-predicted KLT (keeping exact Orca 4px tracking border!)
  - Optional td_cam = +4.0 ms wrist-camera-vs-head-cube alignment
  - Progressive Stage-0 coarse triangulation for Pure-CPU (zero VGGT, zero GPU) mode!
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
sys.path.insert(0, str(OUT))
import route_a_wrist_map_pnp as ra
import route_c_local_gyro_ba as rc
import route_d_vggt_gyro_ba as rd
import route_d_plus_accel as rdp
import route_e_spherical_viba as re1
import route_e_v2 as re2


def build_exact_orca_tracks_uv(frames, win_start, win_end, K, D, mask_x, R_C_prior,
                               gyro_klt_fixed=False, dR_cam_gyro=None):
    """BIT-FOR-BIT identical to rc.build_local_tracks when gyro_klt_fixed=False (preserving exact 4..mask_x-2
    KLT tracking border!), while also storing original raw pixels (u, v) for exact Kannala-Brandt BA."""
    mask = np.zeros((400, 640), dtype=np.uint8)
    mask[:, :mask_x] = 255
    mask[:8, :] = 0; mask[-8:, :] = 0; mask[:, :8] = 0

    klt_params = dict(winSize=(21, 21), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    klt_init = dict(**klt_params, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    active, finished, next_tid = {}, [], 0

    for fi in range(win_start, win_end):
        im = frames[fi]
        if fi > win_start and len(active) > 0:
            tids = list(active.keys())
            p0 = np.array([active[t][-1][1:] for t in tids], dtype=np.float32)
            if gyro_klt_fixed:
                rays0 = ra.undistort_kb_rays(p0.astype(np.float64), K, D)
                rays1_pred = rays0 @ dR_cam_gyro[fi - 1]
                ok_p = rays1_pred[:, 2] > 0.05
                p1_init = p0.copy()
                if ok_p.any():
                    p1_init[ok_p] = ra.project_kb(rays1_pred[ok_p], K, D).astype(np.float32)
                p1, st1, _ = cv2.calcOpticalFlowPyrLK(frames[fi - 1], im, p0.reshape(-1, 1, 2), p1_init.reshape(-1, 1, 2), **klt_init)
                rays1 = ra.undistort_kb_rays(p1.reshape(-1, 2).astype(np.float64), K, D)
                rays0_pred = rays1 @ dR_cam_gyro[fi - 1].T
                ok_b = rays0_pred[:, 2] > 0.05
                p0_init = p1.reshape(-1, 2).copy()
                if ok_b.any():
                    p0_init[ok_b] = ra.project_kb(rays0_pred[ok_b], K, D).astype(np.float32)
                p0r, st2, _ = cv2.calcOpticalFlowPyrLK(im, frames[fi - 1], p1, p0_init.reshape(-1, 1, 2), **klt_init)
            else:
                p1, st1, _ = cv2.calcOpticalFlowPyrLK(frames[fi - 1], im, p0.reshape(-1, 1, 2), None, **klt_params)
                p0r, st2, _ = cv2.calcOpticalFlowPyrLK(im, frames[fi - 1], p1, None, **klt_params)
            fb = np.linalg.norm(p0 - p0r.reshape(-1, 2), axis=1)
            p1_2d = p1.reshape(-1, 2)
            new_active = {}
            for tid, pt, s1, s2, e_fb in zip(tids, p1_2d, st1.ravel(), st2.ravel(), fb):
                u, v = float(pt[0]), float(pt[1])
                if s1 == 1 and s2 == 1 and e_fb < 0.7 and 4 <= u < mask_x - 2 and 4 <= v < 396:
                    active[tid].append((fi, u, v))
                    new_active[tid] = active[tid]
                else:
                    if len(active[tid]) >= 5:
                        finished.append(active[tid])
            active = new_active

        if (fi - win_start) % 4 == 0 or len(active) < 120:
            m = mask.copy()
            for tr in active.values():
                u, v = tr[-1][1:]
                cv2.circle(m, (int(round(u)), int(round(v))), 10, 0, -1)
            need = 280 - len(active)
            if need > 10:
                cs = cv2.goodFeaturesToTrack(im, maxCorners=need, qualityLevel=0.01, minDistance=10, mask=m, blockSize=5)
                if cs is not None:
                    for u, v in cs.reshape(-1, 2):
                        active[next_tid] = [(fi, float(u), float(v))]
                        next_tid += 1
    for tr in active.values():
        if len(tr) >= 5:
            finished.append(tr)

    tracks = []
    for tr in finished:
        sub = tr[::2] if len(tr) > 12 else tr
        if len(tr) > 12 and sub[-1][0] != tr[-1][0]:
            sub.append(tr[-1])
        pts = np.array([[u, v] for _, u, v in sub], dtype=np.float64)
        rays = ra.undistort_kb_rays(pts, K, D)
        ok = rays[:, 2] > 0.28
        if ok.sum() < 4:
            continue
        obs = [(sub[i][0], rays[i, 0] / rays[i, 2], rays[i, 1] / rays[i, 2], rays[i], pts[i, 0], pts[i, 1])
               for i in range(len(sub)) if ok[i]]
        tracks.append(obs)

    # Exact Orca SIFT revisit tracks
    sift = cv2.SIFT_create(nfeatures=900)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    kf_idx = list(range(win_start, win_end, 5))
    feats = {}
    for fi in kf_idx:
        kps, desc = sift.detectAndCompute(frames[fi], mask)
        if desc is not None and len(kps) >= 20:
            pts = np.array([kp.pt for kp in kps], dtype=np.float64)
            rays = ra.undistort_kb_rays(pts, K, D)
            feats[fi] = (pts, rays, desc)
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x]); x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry: parent[ry] = rx
    kfv = [fi for fi in kf_idx if fi in feats]
    nk = len(kfv)
    R_kf = np.array([R_C_prior[fi] for fi in kfv])
    for i in range(nk):
        dR = R_kf[i].T @ R_kf
        angs = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
        cands = {i + s for s in (1, 2, 4, 8) if i + s < nk}
        rev = [j for j in range(i + 10, nk) if angs[j] < 45.0]
        if len(rev) > 10:
            rev = [rev[k] for k in np.linspace(0, len(rev) - 1, 10).astype(int)]
        cands.update(rev)
        f1 = kfv[i]; _, r1, d1 = feats[f1]
        for j in sorted(cands):
            f2 = kfv[j]; _, r2, d2 = feats[f2]
            ms = bf.knnMatch(d1, d2, k=2)
            good = [m for m, nn in ms if m.distance < 0.72 * nn.distance and r1[m.queryIdx, 2] > 0.28 and r2[m.trainIdx, 2] > 0.28]
            if len(good) < 12: continue
            p1 = r1[[m.queryIdx for m in good], :2] / r1[[m.queryIdx for m in good], 2:3]
            p2 = r2[[m.trainIdx for m in good], :2] / r2[[m.trainIdx for m in good], 2:3]
            try:
                E, inl = cv2.findEssentialMat(p1, p2, np.eye(3), cv2.RANSAC, 0.999, 0.005)
            except cv2.error:
                continue
            if E is None or inl is None or int(inl.sum()) < 12: continue
            for m, ok in zip(good, inl.ravel().astype(bool)):
                if ok: union((f1, m.queryIdx), (f2, m.trainIdx))
    sift_groups = {}
    for node in list(parent.keys()):
        sift_groups.setdefault(find(node), []).append(node)
    for nodes in sift_groups.values():
        by_f = {}
        for fi, ki in nodes:
            if fi not in by_f: by_f[fi] = ki
        if len(by_f) < 3: continue
        obs = []
        for fi, ki in sorted(by_f.items()):
            pt = feats[fi][0][ki]; ray = feats[fi][1][ki]
            obs.append((fi, ray[0] / ray[2], ray[1] / ray[2], ray, pt[0], pt[1]))
        tracks.append(obs)
    return tracks


def fit_local_flank_gravity(p_G, R_G, a_bar_g, B_bar_g, sgn, b_a, t_gi, dt, non_hold, clip_flag, ws, we):
    """Estimate local world gravity vector g_w_local strictly on local +/-4s non-holdout flanks [ws, we)
    (zero leakage! Removes Hw's 3.75 deg = 0.64 m/s^2 episode orientation drift)."""
    idx = np.arange(max(1, ws + 1), min(len(p_G) - 1, we - 1))
    ok = non_hold[idx] & non_hold[idx - 1] & non_hold[idx + 1] & (~clip_flag[idx])
    idx = idx[ok]
    if len(idx) < 20:
        return None
    dt2 = dt * dt
    a_gt = (p_G[idx + 1] - 2.0 * p_G[idx] + p_G[idx - 1]) / dt2
    ddR = (R_G[idx + 1] - 2.0 * R_G[idx] + R_G[idx - 1]) / dt2
    a_pred_nog = (sgn * np.einsum("nij,nj->ni", R_G[idx], a_bar_g[idx])
                  - np.einsum("nij,njk,k->ni", R_G[idx], B_bar_g[idx], b_a)
                  - np.einsum("nij,j->ni", ddR, t_gi))
    res_g = a_gt - a_pred_nog
    # Robust coordinate-wise Huber/median gravity estimate!
    g0 = np.median(res_g, axis=0)
    sol = least_squares(lambda g: (res_g - g[None, :]).ravel(), g0, loss="huber", f_scale=0.5).x
    return sol


def solve_route_f(tracks, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior, dR_cam_gyro,
                  a_bar_g, B_bar_g, R_gc, sgn, b_a, g_w_win, l_ic, dt, K, D,
                  c_init_150, c_vggt_150=None, vggt_rot_dis_150=None, vggt_step_sigma_m=0.035,
                  proj_mode="pinhole", w_acc_imu=360.0, huber_acc_mps2=2.2,
                  use_rot_grav_jac=True, use_delta_bg=True, cauchy_scale=1.0,
                  progressive_stage0=False, w_dg_sigma=0.8):
    """Vectorized Schur-Complement VI-BA with exact lever-arm preintegration, local gravity g_w_win,
    rotation-coupled gravity Jacobian, and 3-DoF free local gyro bias delta_bg in 6-DoF BA."""
    L = b_end - a
    n_win = win_end - win_start
    fx, fy = K[0, 0], K[1, 1]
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
            if np.degrees(np.arccos(np.clip((ds @ ds.T).min(), -1.0, 1.0))) < 2.0:
                continue
            X = rc.triangulate_track_vec(cs, ds)
            if X is None or not np.all(np.isfinite(X)):
                continue
            good_o = []
            for li, o in zip(lidx, valid_o):
                Xc = R_cur[li].T @ (X - c_cur[li])
                if Xc[2] < min_z or Xc[2] > 7.0:
                    continue
                if proj_mode == "kb_exact":
                    uv = ra.project_kb(Xc[None, :], K, D)[0]
                    err = np.hypot(uv[0] - o[4], uv[1] - o[5])
                else:
                    err = np.hypot(fx * (Xc[0] / Xc[2] - o[1]), fy * (Xc[1] / Xc[2] - o[2]))
                if err < max_px_init:
                    good_o.append((li, o[1], o[2], o[4], o[5]))
            if len(good_o) < 3:
                continue
            fset = [free_idx[li] for li, _, _, _, _ in good_o if free_idx[li] >= 0]
            if not fset:
                continue
            cand_X.append(X); cand_obs.append(good_o); cand_fset.append(fset)

        n_cand = len(cand_X)
        if n_cand == 0:
            return (np.zeros((0, 3)), np.zeros(0, np.int32), np.zeros(0, np.int32),
                    np.zeros(0), np.zeros(0), np.zeros((0, 2)))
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
        oc, op, oxn, oyn, ouv = [], [], [], [], []
        for new_pid, orig_i in enumerate(chosen):
            for li, xn, yn, u, v in cand_obs[orig_i]:
                oc.append(li); op.append(new_pid); oxn.append(xn); oyn.append(yn); ouv.append((u, v))
        return (X_arr, np.array(oc, np.int32), np.array(op, np.int32),
                np.array(oxn, np.float64), np.array(oyn, np.float64), np.array(ouv, np.float64))

    def add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dbg_cur, dof, w_vel=8.0):
        a0 = a - win_start
        dg_off = L * dof
        dbg_off = L * dof + 3

        # 1. Velocity conditioning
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

        # 2. Forster triangular-preintegrated lever-arm 300 Hz accelerometer factor!
        for t in range(L):
            li = a0 + t
            Rm_g = R_cur[li - 1] @ R_gc_T
            Rc_g = R_cur[li] @ R_gc_T
            Rp_g = R_cur[li + 1] @ R_gc_T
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
                if t - 1 >= 0:
                    blocks.append(((t - 1) * 6 + 3, R_cur[li - 1] @ re1.skew_mat(l_ic_cam)))
                if t + 1 < L:
                    blocks.append(((t + 1) * 6 + 3, R_cur[li + 1] @ re1.skew_mat(l_ic_cam)))

            for s1, J1 in blocks:
                g_aug[s1:s1+3] += wa2 * (J1.T @ r)
                for s2, J2 in blocks:
                    H_aug[s1:s1+3, s2:s2+3] += wa2 * (J1.T @ J2)

        w_dg2 = 1.0 / (w_dg_sigma ** 2)
        H_aug[dg_off:dg_off+3, dg_off:dg_off+3] += w_dg2 * np.eye(3)
        g_aug[dg_off:dg_off+3] += w_dg2 * dg_cur

        # 3. Optional gyro-gated VGGT relative-displacement prior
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

        # 4. Gyro relative-rotation prior in 6-DoF mode (+ optional 3-DoF free local gyro bias delta_bg!)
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

    def run_schur(c_cur, R_cur, dg_cur, dbg_cur, X, obs_cam, obs_pt, obs_xn, obs_yn, obs_uv, dof=3, n_iter=15, cauchy_px=2.0):
        n_pts = len(X)
        if n_pts < 10:
            return c_cur, R_cur, dg_cur, dbg_cur, X, np.inf
        cam_fidx = free_idx[obs_cam]
        is_free_obs = cam_fidx >= 0
        lam = 1e-2
        n_c = L * dof
        n_extra = 6 if (dof == 6 and use_delta_bg) else 3
        c_px = cauchy_px * cauchy_scale

        for _ in range(n_iter):
            Rc_obs = R_cur[obs_cam]
            Xc = np.einsum("nji,nj->ni", Rc_obs, X[obs_pt] - c_cur[obs_cam])
            if proj_mode == "kb_exact":
                uv_pred, Jp = re2.project_kb_with_jac(Xc, K, D)
                e = uv_pred - obs_uv
                r2 = e[:, 0] * e[:, 0] + e[:, 1] * e[:, 1]
                w = np.where(Xc[:, 2] > 0.12, 1.0 / (1.0 + r2 / (c_px * c_px)), 0.0)
            else:
                z = np.maximum(Xc[:, 2], 0.05)
                inv_z = 1.0 / z; inv_z2 = inv_z * inv_z
                ex = fx * (Xc[:, 0] * inv_z - obs_xn)
                ey = fy * (Xc[:, 1] * inv_z - obs_yn)
                e = np.stack([ex, ey], axis=1)
                w = np.where(Xc[:, 2] > 0.12, 1.0 / (1.0 + (ex * ex + ey * ey) / (c_px * c_px)), 0.0)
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

            H_aug = np.zeros((n_c + n_extra, n_c + n_extra), dtype=np.float64)
            g_aug = np.zeros(n_c + n_extra, dtype=np.float64)
            for ci in range(L):
                H_aug[ci*dof:(ci+1)*dof, ci*dof:(ci+1)*dof] = H_cc_diag[ci]
            g_aug[:n_c] = g_c_arr.ravel()
            add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dbg_cur, dof)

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
            dx_dbg = dx_aug[n_c+3:n_c+6] if n_extra == 6 else np.zeros(3)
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
            if n_extra == 6:
                dbg_cur = dbg_cur + np.clip(dx_dbg, -0.02, 0.02)
            X = X + np.clip(dx_p, -0.2, 0.2)
            if np.max(np.abs(dx_c_2d[:, :3])) < 1e-4:
                break
            lam = max(lam * 0.7, 1e-4)

        Xc = np.einsum("nji,nj->ni", R_cur[obs_cam], X[obs_pt] - c_cur[obs_cam])
        z = np.maximum(Xc[:, 2], 0.05)
        err_px = np.hypot(fx * (Xc[:, 0] / z - obs_xn), fy * (Xc[:, 1] / z - obs_yn))
        return c_cur, R_cur, dg_cur, dbg_cur, X, float(np.median(err_px))

    if progressive_stage0:
        X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=45.0, min_z=0.16, max_pts=1500)
        c, R_C, delta_g, delta_bg, X, _ = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, dof=3, n_iter=15, cauchy_px=7.0)
    X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=12.0, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, delta_bg, X, _ = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, dof=3, n_iter=15, cauchy_px=2.5)
    X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=5.5, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, delta_bg, X, _ = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, dof=3, n_iter=15, cauchy_px=1.8)
    X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=4.0, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, delta_bg, X, med_px = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, dof=6, n_iter=20, cauchy_px=1.3)

    a0 = a - win_start
    return c[a0:a0 + L], R_C[a0:a0 + L], len(X), len(oc), med_px, delta_g, delta_bg


def test_delta_bg_jacobian():
    rng = np.random.default_rng(9)
    R0 = Rot.random(random_state=rng).as_matrix()
    dR = Rot.from_rotvec(rng.normal(0, 0.05, 3)).as_matrix()
    R1 = R0 @ dR @ Rot.from_rotvec(rng.normal(0, 0.002, 3)).as_matrix()
    dt = 1.0 / 30.0
    dbg = np.zeros(3)
    def r_fn(b):
        dRb = dR @ Rot.from_rotvec(-b * dt).as_matrix()
        return Rot.from_matrix((R0 @ dRb).T @ R1).as_rotvec()
    J_fd = np.zeros((3, 3))
    eps = 1e-7
    for k in range(3):
        dv = np.zeros(3); dv[k] = eps
        J_fd[:, k] = (r_fn(dbg + dv) - r_fn(dbg - dv)) / (2 * eps)
    err = np.max(np.abs(J_fd - dt * np.eye(3)))
    print(f"delta_bg Jacobian max abs err: {err:.3e}")
    assert err < 1e-4


def main():
    if "--test-jacobians" in sys.argv:
        test_delta_bg_jacobian()
        re2.test_kb_jacobian()
        re1.test_jacobians()
        return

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

    arm_data = {}
    for ep, cfg in ra.EP_CFG.items():
        off, n = cfg["off"], cfg["n"]
        hold = np.zeros(n, dtype=bool)
        for a, b in cfg["hold"]: hold[a:b] = True
        t_frames = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")["t_rel_s"].to_numpy()
        for grip, g_all in [("A", gAw), ("B", gBw)]:
            P = g_all[off:off+n]
            p_G = P[:, :3]; R_G = Rot.from_quat(P[:, 3:7]).as_matrix()
            non_hold = (~hold) & (ps_all[off:off+n, 0 if grip == "A" else 1] == 1)
            K, D = ra.load_calib_640(grip)
            R_gc, t_gc = Tgc_rig[grip]
            _, _, R_rect, _, _ = rd.make_undistort_maps_clean(K, D, ra.MASK_X[grip])
            imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[grip]}.parquet")
            t_imu = imu["t_rel_s"].to_numpy()
            gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
            acc = np.column_stack([imu["accel_x"].to_numpy(), imu["accel_y"].to_numpy(), imu["accel_z"].to_numpy()])

            R_G_or, dR_g_or, td, R_gi, b_g, _ = re1.fit_gyro_robust_and_endpoint_bias(R_G, t_imu, gyro, t_frames, non_hold, cfg["hold"], "orca_gyro")
            dR_c_or = np.einsum("ji,njk,kl->nil", R_gc, dR_g_or, R_gc)
            R_C_or = np.einsum("nij,jk->nik", R_G_or, R_gc)

            a_w_orca, dt, _ = rdp.fit_accel_model(p_G, R_G, R_G_or, R_gi, t_imu, acc, t_frames, td, non_hold)
            a_bar_g, B_bar_g, _, clip_flag = re1.preintegrate_accel_body_triangular(t_imu, gyro, acc, t_frames, td, b_g, R_gi)
            sgn, b_a, g_w, t_gi, _ = re1.fit_accel_lever_model(p_G, R_G, a_bar_g, B_bar_g, dt, non_hold, clip_flag)

            c_known = p_G + np.einsum("nij,j->ni", R_G, t_gc)
            frames = ra.load_video_gray(grip, off, n)

            win_data = {}
            for a, b in cfg["hold"]:
                ws, we = max(0, a - 120), min(n, b + 120)
                tr_or = build_exact_orca_tracks_uv(frames, ws, we, K, D, ra.MASK_X[grip], R_C_or, gyro_klt_fixed=False)
                tr_gk = build_exact_orca_tracks_uv(frames, ws, we, K, D, ra.MASK_X[grip], R_C_or, gyro_klt_fixed=True, dR_cam_gyro=dR_c_or)
                gw_loc = fit_local_flank_gravity(p_G, R_G, a_bar_g, B_bar_g, sgn, b_a, t_gi, dt, non_hold, clip_flag, ws, we)
                if gw_loc is None:
                    gw_loc = g_w.copy()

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

                # Pure-CPU anchor-PnP init (exact rc tracks)
                tr_or_5 = [[(o[0], o[4], o[5], o[3], None) for o in t] for t in tr_or]
                c_pnp = re2.init_cpu_pnp_smooth(tr_or_5, a, b, non_hold, c_known, R_C_or, K, D)
                win_data[(a, b)] = dict(ws=ws, we=we, tr_or=tr_or, tr_gk=tr_gk, gw_loc=gw_loc,
                                        cv_or=cv_or, vd_or=vd_or, c_pnp=c_pnp)
            arm_data[(ep, grip)] = dict(
                cfg=cfg, n=n, hold=hold, non_hold=non_hold, p_G=p_G, R_G=R_G, K=K, D=D, R_gc=R_gc, t_gc=t_gc,
                c_known=c_known, dt=dt, a_w_orca=a_w_orca, a_bar_g=a_bar_g, B_bar_g=B_bar_g,
                sgn=sgn, b_a=b_a, g_w=g_w, t_gi=t_gi, R_G_or=R_G_or, dR_c_or=dR_c_or, R_C_or=R_C_or,
                win_data=win_data,
            )
    print(f"Precomputed exact tracks & local gravity in {time.time() - t0:.1f}s!", flush=True)

    EXPS = [
        # --- HYBRID (exact Orca tracks: F0 MUST reproduce 18.60 mm!) ---
        ("F0_exact_dplus",       dict(vggt=True,  tr="or", proj="pinhole",  imu="orca",  loc_g=False, rot_jac=False, dbg=False, hub=0.0, w_acc=240.0, c_s=1.0,  st0=False, wdg=1.0)),
        ("F1_lever_w240",        dict(vggt=True,  tr="or", proj="pinhole",  imu="lever", loc_g=False, rot_jac=False, dbg=False, hub=0.0, w_acc=240.0, c_s=1.0,  st0=False, wdg=1.0)),
        ("F2_lever_w360_hub",    dict(vggt=True,  tr="or", proj="pinhole",  imu="lever", loc_g=False, rot_jac=False, dbg=False, hub=2.2, w_acc=360.0, c_s=1.0,  st0=False, wdg=1.0)),
        ("F3_lever_w500_hub",    dict(vggt=True,  tr="or", proj="pinhole",  imu="lever", loc_g=False, rot_jac=False, dbg=False, hub=2.0, w_acc=500.0, c_s=1.0,  st0=False, wdg=1.0)),
        ("F4_plus_loc_gw_w360",  dict(vggt=True,  tr="or", proj="pinhole",  imu="lever", loc_g=True,  rot_jac=False, dbg=False, hub=2.2, w_acc=360.0, c_s=1.0,  st0=False, wdg=0.5)),
        ("F5_plus_rotjac_dbg",   dict(vggt=True,  tr="or", proj="pinhole",  imu="lever", loc_g=True,  rot_jac=True,  dbg=True,  hub=2.2, w_acc=360.0, c_s=1.0,  st0=False, wdg=0.5)),
        ("F6_pin_w500_full",     dict(vggt=True,  tr="or", proj="pinhole",  imu="lever", loc_g=True,  rot_jac=True,  dbg=True,  hub=2.0, w_acc=500.0, c_s=1.0,  st0=False, wdg=0.5)),
        ("F7_pin_gk_w500_full",  dict(vggt=True,  tr="gk", proj="pinhole",  imu="lever", loc_g=True,  rot_jac=True,  dbg=True,  hub=2.0, w_acc=500.0, c_s=1.0,  st0=False, wdg=0.5)),
        ("F8_kb_w240_full",      dict(vggt=True,  tr="or", proj="kb_exact", imu="lever", loc_g=True,  rot_jac=True,  dbg=True,  hub=2.2, w_acc=240.0, c_s=0.85, st0=False, wdg=0.5)),
        ("F9_kb_w360_full",      dict(vggt=True,  tr="or", proj="kb_exact", imu="lever", loc_g=True,  rot_jac=True,  dbg=True,  hub=2.2, w_acc=360.0, c_s=0.85, st0=False, wdg=0.5)),
        ("F10_kb_gk_w360_full",  dict(vggt=True,  tr="gk", proj="kb_exact", imu="lever", loc_g=True,  rot_jac=True,  dbg=True,  hub=2.2, w_acc=360.0, c_s=0.85, st0=False, wdg=0.5)),
        # --- PURE CPU (ZERO VGGT, ZERO GPU, exact Orca tracks!) ---
        ("P0_cpu_lever_w360",    dict(vggt=False, tr="or", proj="pinhole",  imu="lever", loc_g=True,  rot_jac=True,  dbg=True,  hub=2.2, w_acc=360.0, c_s=1.0,  st0=False, wdg=0.5)),
        ("P1_cpu_lever_w500_st0",dict(vggt=False, tr="or", proj="pinhole",  imu="lever", loc_g=True,  rot_jac=True,  dbg=True,  hub=2.0, w_acc=500.0, c_s=1.0,  st0=True,  wdg=0.5)),
        ("P2_cpu_kb_w360_st0",   dict(vggt=False, tr="or", proj="kb_exact", imu="lever", loc_g=True,  rot_jac=True,  dbg=True,  hub=2.2, w_acc=360.0, c_s=0.85, st0=True,  wdg=0.5)),
        ("P3_cpu_gk_kb_w360_st0",dict(vggt=False, tr="gk", proj="kb_exact", imu="lever", loc_g=True,  rot_jac=True,  dbg=True,  hub=2.2, w_acc=360.0, c_s=0.85, st0=True,  wdg=0.5)),
    ]

    all_res = {}
    best_hyb = (999.0, None, None)
    best_cpu = (999.0, None, None)
    print(f"\n{'Experiment':22s} | {'ep1A':>6s} {'ep1B':>6s} {'ep2A':>6s} {'ep2B':>6s} | {'4-Arm':>6s} {'Pool':>6s} {'RMS':>6s} {'Med':>6s} | {'<20':>4s} {'Best':>5s} {'Tele':>4s} {'t(s)':>5s}")
    print("-" * 108)

    for name, cf in EXPS:
        te0 = time.time()
        arm_means, arm_rmss, arm_meds, all_w, all_w_rms2 = [], [], [], [], []
        tele_tot = 0
        per_arm = {}
        trajs_cur = {}
        for ep in ["ep1", "ep2"]:
            for grip in ["A", "B"]:
                d = arm_data[(ep, grip)]
                p_full = d["p_G"].copy()
                errs, rot_errs, w_recs = [], [], []
                for a, b in d["cfg"]["hold"]:
                    wd = d["win_data"][(a, b)]
                    tr = wd[f"tr_{cf['tr']}"]
                    cv = wd["cv_or"] if cf["vggt"] else None
                    vd = wd["vd_or"] if cf["vggt"] else None
                    c_init = cv if cf["vggt"] else wd["c_pnp"]
                    vsig = 0.035 if cf["vggt"] else 0.0

                    if cf["imu"] == "orca":
                        tr4 = [[(o[0], o[1], o[2], o[3]) for o in t] for t in tr]
                        c_opt, R_C_opt, n_pts, n_obs, med_px, dg = rdp.solve_hybrid_vi_ba(
                            tr4, a, b, wd["ws"], wd["we"], d["non_hold"], d["c_known"], d["R_C_or"], d["dR_c_or"],
                            c_init, vd, d["a_w_orca"], d["R_G_or"], d["t_gc"], d["dt"], d["K"][0,0], d["K"][1,1],
                            vggt_step_sigma_m=vsig, w_acc_imu=cf["w_acc"]
                        )
                    else:
                        l_ic = d["t_gc"] - d["t_gi"]
                        gw_use = wd["gw_loc"] if cf["loc_g"] else d["g_w"]
                        c_opt, R_C_opt, n_pts, n_obs, med_px, dg, dbg = solve_route_f(
                            tr, a, b, wd["ws"], wd["we"], d["non_hold"], d["c_known"], d["R_C_or"], d["dR_c_or"],
                            d["a_bar_g"], d["B_bar_g"], d["R_gc"], d["sgn"], d["b_a"], gw_use, l_ic, d["dt"],
                            d["K"], d["D"], c_init_150=c_init, c_vggt_150=cv, vggt_rot_dis_150=vd,
                            vggt_step_sigma_m=vsig, proj_mode=cf["proj"], w_acc_imu=cf["w_acc"],
                            huber_acc_mps2=cf["hub"], use_rot_grav_jac=cf["rot_jac"], use_delta_bg=cf["dbg"],
                            cauchy_scale=cf["c_s"], progressive_stage0=cf["st0"], w_dg_sigma=cf["wdg"]
                        )
                    R_G_opt = np.einsum("nij,kj->nik", R_C_opt, d["R_gc"])
                    p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, d["t_gc"])
                    p_full[a:b] = p_G_opt
                    e_mm = np.linalg.norm(p_G_opt - d["p_G"][a:b], axis=1) * 1000.0
                    dR = R_G_opt.swapaxes(1, 2) @ d["R_G"][a:b]
                    r_deg = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
                    errs.append(e_mm); rot_errs.append(r_deg)
                    wm = float(np.mean(e_mm)); wr = float(np.sqrt(np.mean(e_mm**2)))
                    all_w.append(wm); all_w_rms2.append(wr**2)
                    w_recs.append({
                        "win": [a, b], "mean_mm": round(wm, 2), "rms_mm": round(wr, 2),
                        "med_mm": round(float(np.median(e_mm)), 2), "p90_mm": round(float(np.percentile(e_mm, 90)), 2),
                        "max_mm": round(float(np.max(e_mm)), 2), "rot_med_deg": round(float(np.median(r_deg)), 2),
                    })
                sp = np.linalg.norm(np.diff(p_full, axis=0), axis=1) * 30.0
                nt = int((sp > 3.0).sum()); tele_tot += nt
                cat = np.concatenate(errs); cat_r = np.concatenate(rot_errs)
                am = float(np.mean(cat)); ar = float(np.sqrt(np.mean(cat**2))); amd = float(np.median(cat))
                arm_means.append(am); arm_rmss.append(ar); arm_meds.append(amd)
                per_arm[f"{ep}_{grip}"] = {
                    "mean_mm": round(am, 2), "rms_mm": round(ar, 2), "med_mm": round(amd, 2),
                    "rot_med_deg": round(float(np.median(cat_r)), 2), "tele": nt,
                    "peak_speed_mps": round(float(sp.max()), 3), "windows": w_recs,
                }
                trajs_cur[f"{ep}_{grip}_est"] = p_full
                trajs_cur[f"{ep}_{grip}_ref"] = d["p_G"]
        m4 = float(np.mean(arm_means)); mp = float(np.mean(all_w)); rms4 = float(np.mean(arm_rmss)); med4 = float(np.mean(arm_meds))
        nlt = sum(1 for x in all_w if x < 20.0); bestw = min(all_w); dt_e = time.time() - te0
        print(f"{name:22s} | {arm_means[0]:6.2f} {arm_means[1]:6.2f} {arm_means[2]:6.2f} {arm_means[3]:6.2f} | "
              f"{m4:6.2f} {mp:6.2f} {rms4:6.2f} {med4:6.2f} | {nlt:2d}/12 {bestw:5.1f} {tele_tot:4d} {dt_e:5.1f}", flush=True)
        all_res[name] = {
            "cfg": cf, "4arm_mean_mm": round(m4, 2), "pooled_mean_mm": round(mp, 2),
            "pooled_rms_mm": round(float(np.sqrt(np.mean(all_w_rms2))), 2),
            "4arm_rms_mm": round(rms4, 2), "4arm_med_mm": round(med4, 2),
            "wins_lt_20": nlt, "best_win_mm": round(bestw, 2), "teleports": tele_tot,
            "arms": per_arm,
        }
        if cf["vggt"] and m4 < best_hyb[0]:
            best_hyb = (m4, name, trajs_cur)
        if (not cf["vggt"]) and m4 < best_cpu[0]:
            best_cpu = (m4, name, trajs_cur)

    json.dump(all_res, open(OUT / "route_f_results.json", "w"), indent=2)
    if best_hyb[2] is not None:
        np.savez_compressed(OUT / "trajs_best_hyb.npz", **best_hyb[2])
        print(f"\nBEST HYBRID: {best_hyb[1]} -> {best_hyb[0]:.2f} mm (saved trajs_best_hyb.npz)")
    if best_cpu[2] is not None:
        np.savez_compressed(OUT / "trajs_best_cpu.npz", **best_cpu[2])
        print(f"BEST PURE-CPU: {best_cpu[1]} -> {best_cpu[0]:.2f} mm (saved trajs_best_cpu.npz)")


if __name__ == "__main__":
    main()
