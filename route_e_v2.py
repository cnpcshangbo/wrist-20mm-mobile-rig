#!/usr/bin/env python3
"""Route E-v2: Modular Visual-Inertial Schur-Complement Bundle Adjustment (Pure-CPU & Hybrid Cached-VGGT)
with exact Kannala-Brandt fisheye pixel BA, tangent-space spherical BA, Forster-style lever-arm IMU
preintegration (t_gi + l_ic = t_gc - t_gi), rotation-coupled gravity Jacobians, endpoint-bias-consistent
SO(3) gyro integration, gyro-predicted KLT, ArUco dynamic masking, and optional td_cam alignment.

100% Zero-Leakage Protocol (strictly ~hold & ps == 1 for all calibration and local anchors).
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
import route_e_spherical_viba as re1


def project_kb_with_jac(Xc, K, D):
    """Exact Kannala-Brandt projection (N,3) -> (uv [N,2], Jp [N,2,3]) vectorized, smooth at r->0 and z<=0."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    k1, k2, k3, k4 = D
    x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    r2 = x * x + y * y
    r = np.sqrt(r2)
    d2 = np.maximum(r2 + z * z, 1e-12)
    theta = np.arctan2(r, z)
    t2 = theta * theta
    t4 = t2 * t2
    t6 = t4 * t2
    t8 = t4 * t4
    td = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8)
    dtd = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8

    small = r < 1e-6
    r_safe = np.where(small, 1.0, r)
    z_safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
    s = np.where(small, 1.0 / z_safe, td / r_safe)
    u = fx * s * x + cx
    v = fy * s * y + cy
    uv = np.stack([u, v], axis=1)

    # coeff = (dtd * z / (d2 * r^2) - td / r^3) for non-small r; 0 for small r
    coeff = np.where(small, 0.0, (dtd * z / (d2 * r_safe * r_safe)) - (td / (r_safe * r_safe * r_safe)))
    Jp = np.zeros((len(Xc), 2, 3), dtype=np.float64)
    Jp[:, 0, 0] = fx * (s + x * x * coeff)
    Jp[:, 0, 1] = fx * (x * y * coeff)
    Jp[:, 0, 2] = fx * np.where(small, -x / (z_safe * z_safe), -dtd * x / d2)
    Jp[:, 1, 0] = fy * (x * y * coeff)
    Jp[:, 1, 1] = fy * (s + y * y * coeff)
    Jp[:, 1, 2] = fy * np.where(small, -y / (z_safe * z_safe), -dtd * y / d2)
    return uv, Jp


def build_tracks_v2(frames, win_start, win_end, K, D, mask_x, R_C_prior, dR_cam_gyro,
                    use_gyro_klt=True, use_aruco_mask=True, min_ray_z=0.12, sift_stride=5):
    """Build KLT + 5-pt Essential SIFT revisit tracks, storing (fi, u, v, ray, B_2x3).
    Crucially keeps 5-pt Essential RANSAC for long-baseline SIFT revisits so 1-4 deg gyro drift
    never drops anchor-to-holdout revisit bridges!"""
    base_mask = np.zeros((400, 640), dtype=np.uint8)
    base_mask[8:392, 8:mask_x] = 255

    masks = {}
    if use_aruco_mask:
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        aruco_det = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        for fi in range(win_start, win_end):
            m = base_mask.copy()
            corners, _, _ = aruco_det.detectMarkers(frames[fi])
            if corners:
                for c in corners:
                    pts = c[0]
                    cx_m, cy_m = pts.mean(0)
                    rad = int(max(np.linalg.norm(pts - [cx_m, cy_m], axis=1)) * 2.2) + 10
                    cv2.circle(m, (int(cx_m), int(cy_m)), rad, 0, -1)
            masks[fi] = m
    else:
        for fi in range(win_start, win_end):
            masks[fi] = base_mask

    # --- 1. Continuous 30 fps Forward-Backward KLT (optional gyro-predicted initial flow) ---
    klt_params = dict(winSize=(21, 21), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    klt_init = dict(**klt_params, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    active = {}
    finished = []
    next_tid = 0

    for fi in range(win_start, win_end):
        im = frames[fi]
        if fi > win_start and len(active) > 0:
            tids = list(active.keys())
            p0 = np.array([active[t][-1][1:] for t in tids], dtype=np.float32)
            if use_gyro_klt:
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

        if (fi - win_start) % 4 == 0 or len(active) < 120:
            m = masks[fi].copy()
            for tr in active.values():
                u, v = tr[-1][1:]
                cv2.circle(m, (int(round(u)), int(round(v))), 10, 0, -1)
            need = 280 - len(active)
            if need > 10:
                cs = cv2.goodFeaturesToTrack(im, maxCorners=need, qualityLevel=0.01,
                                             minDistance=10, mask=m, blockSize=5)
                if cs is not None:
                    for u, v in cs.reshape(-1, 2):
                        active[next_tid] = [(fi, float(u), float(v))]
                        next_tid += 1
    for tr in active.values():
        if len(tr) >= 5:
            finished.append(tr)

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
        pts_ok = pts[ok]
        rays_ok = rays[ok]
        B_ok = re1.make_tangent_basis(rays_ok)
        fids_ok = [sub[i][0] for i in range(len(sub)) if ok[i]]
        obs = [(fids_ok[j], pts_ok[j, 0], pts_ok[j, 1], rays_ok[j], B_ok[j]) for j in range(len(fids_ok))]
        tracks.append(obs)

    # --- 2. SIFT revisit tracks (5-pt Essential RANSAC, immune to 1-4 deg gyro drift!) ---
    sift = cv2.SIFT_create(nfeatures=900)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    kf_idx = list(range(win_start, win_end, sift_stride))
    feats = {}
    for fi in kf_idx:
        kps, desc = sift.detectAndCompute(frames[fi], masks[fi])
        if desc is not None and len(kps) >= 20:
            pts = np.array([kp.pt for kp in kps], dtype=np.float64)
            rays = ra.undistort_kb_rays(pts, K, D)
            feats[fi] = (pts, rays, desc)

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
    for i in range(nk):
        dR = R_kf[i].T @ R_kf
        angs = np.degrees(np.arccos(np.clip((dR[:, 0, 0] + dR[:, 1, 1] + dR[:, 2, 2] - 1.0) * 0.5, -1.0, 1.0)))
        cands = set()
        for s in (1, 2, 4, 8):
            if i + s < nk:
                cands.add(i + s)
        rev = [j for j in range(i + 10, nk) if angs[j] < 45.0]
        if len(rev) > 10:
            rev = [rev[k] for k in np.linspace(0, len(rev) - 1, 10).astype(int)]
        cands.update(rev)
        f1 = kfv[i]
        _, r1, d1 = feats[f1]
        for j in sorted(cands):
            f2 = kfv[j]
            _, r2, d2 = feats[f2]
            ms = bf.knnMatch(d1, d2, k=2)
            # Use ray_z > 0.25 for Essential RANSAC numerical conditioning, while allowing slightly wider matches if ok
            good = [m for m, nn in ms if m.distance < 0.72 * nn.distance
                    and r1[m.queryIdx, 2] > 0.25 and r2[m.trainIdx, 2] > 0.25]
            if len(good) < 12:
                continue
            p1 = r1[[m.queryIdx for m in good], :2] / r1[[m.queryIdx for m in good], 2:3]
            p2 = r2[[m.trainIdx for m in good], :2] / r2[[m.trainIdx for m in good], 2:3]
            try:
                E, inl = cv2.findEssentialMat(p1, p2, np.eye(3), cv2.RANSAC, 0.999, 0.005)
            except cv2.error:
                continue
            if E is None or inl is None or int(inl.sum()) < 12:
                continue
            # Also verify Essential rotation is roughly compatible with gyro prior (within 15 deg) to reject
            # pairs locked onto a moving hand/cube!
            n_in, R_21, _, _ = cv2.recoverPose(E, p1, p2, np.eye(3), mask=inl)
            if n_in < 12:
                continue
            R_21_prior = R_C_prior[f2].T @ R_C_prior[f1]
            d_ang = np.degrees(np.arccos(np.clip((np.trace(R_21.T @ R_21_prior) - 1.0) * 0.5, -1.0, 1.0)))
            if d_ang > 15.0:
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
        pts_ok = np.array([feats[fi][0][by_f[fi]] for fi in fids], dtype=np.float64)
        rays_ok = np.array([feats[fi][1][by_f[fi]] for fi in fids], dtype=np.float64)
        B_ok = re1.make_tangent_basis(rays_ok)
        obs = [(fids[j], pts_ok[j, 0], pts_ok[j, 1], rays_ok[j], B_ok[j]) for j in range(len(fids))]
        tracks.append(obs)
    return tracks


def init_cpu_pnp_smooth(tracks, a, b_end, is_anchor, c_known, R_C_prior, K, D):
    """Route C-v1's clean Anchor-PnP + smooth trajectory initializer (upgraded to exact KB pixel check).
    Does NOT over-weight 5s pure-IMU double integration during initialization!"""
    L = b_end - a
    c_start, c_end = c_known[a - 1], c_known[b_end]
    c_lin = np.array([(1.0 - (i + 1) / (L + 1)) * c_start + ((i + 1) / (L + 1)) * c_end for i in range(L)])

    anc_pts_by_f = {fi: [] for fi in range(a, b_end)}
    for tr in tracks:
        anc_obs = [o for o in tr if is_anchor[o[0]]]
        if len(anc_obs) < 2:
            continue
        cs = np.array([c_known[o[0]] for o in anc_obs])
        ds = np.array([R_C_prior[o[0]] @ o[3] for o in anc_obs])
        if np.degrees(np.arccos(np.clip((ds @ ds.T).min(), -1.0, 1.0))) < 3.0:
            continue
        X = rc.triangulate_track_vec(cs, ds)
        if X is None or not np.all(np.isfinite(X)):
            continue
        ok_cnt = 0
        for o in anc_obs:
            Xc = R_C_prior[o[0]].T @ (X - c_known[o[0]])
            if np.linalg.norm(Xc) < 0.14 or np.linalg.norm(Xc) > 7.5 or Xc[2] < 0.02:
                continue
            uv = ra.project_kb(Xc[None, :], K, D)[0]
            if np.hypot(uv[0] - o[1], uv[1] - o[2]) < 3.0:
                ok_cnt += 1
        if ok_cnt < 2:
            continue
        for o in tr:
            if a <= o[0] < b_end:
                anc_pts_by_f[o[0]].append((o[1], o[2], o[3], X))

    rng = np.random.default_rng(0)
    init_obs_c = np.zeros((L, 3))
    init_obs_w = np.zeros(L)
    for i in range(L):
        fi = a + i
        plist = anc_pts_by_f[fi]
        if len(plist) < 5:
            continue
        uv_arr = np.array([[p[0], p[1]] for p in plist])
        rays_arr = np.array([p[2] for p in plist])
        X_arr = np.array([p[3] for p in plist])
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
            vz = Xc[:, 2] > 0.05
            if vz.sum() <= best_cnt:
                continue
            uv_p = ra.project_kb(Xc[vz], K, D)
            err = np.hypot(uv_p[:, 0] - uv_arr[vz, 0], uv_p[:, 1] - uv_arr[vz, 1])
            cnt = int((err < 4.5).sum())
            if cnt > best_cnt:
                best_cnt = cnt; best_c = cc
        if best_c is not None and best_cnt >= 5:
            init_obs_c[i] = best_c
            init_obs_w[i] = min(best_cnt, 30) / 10.0

    if (init_obs_w > 0).any():
        return ra.smooth_window_positions(init_obs_c, init_obs_w, c_start, c_end, lam_vel=0.2, lam_acc=15.0)
    return c_lin


def solve_vi_ba_v2(tracks, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior, dR_cam_gyro,
                   a_bar_g, B_bar_g, R_gc, sgn, b_a, g_w, l_ic, dt, K, D,
                   c_init_150, c_vggt_150=None, vggt_rot_dis_150=None, vggt_step_sigma_m=0.035,
                   proj_mode="kb_exact", w_acc_imu=260.0, huber_acc_mps2=2.2,
                   use_rot_grav_jac=True, use_delta_ba=True, cauchy_scale=1.0):
    """3-stage Progressive Vectorized Schur-Complement VI-BA supporting kb_exact / spherical / pinhole
    and optional cached VGGT relative-motion prior."""
    L = b_end - a
    n_win = win_end - win_start
    fx, fy = K[0, 0], K[1, 1]
    f_avg = 0.5 * (fx + fy)
    dt2 = dt * dt
    R_C = R_C_prior[win_start:win_end].copy()
    c = c_known[win_start:win_end].copy()
    c[a - win_start:b_end - win_start] = c_init_150.copy()
    delta_g = np.zeros(3, dtype=np.float64)
    delta_ba = np.zeros(3, dtype=np.float64)
    n_extra = 6 if use_delta_ba else 3

    free_idx = np.full(n_win, -1, dtype=np.int32)
    for i in range(L):
        free_idx[a - win_start + i] = i

    a_bar_w = a_bar_g[win_start:win_end]
    B_bar_w = B_bar_g[win_start:win_end]
    R_gc_T = R_gc.T
    l_ic_cam = R_gc_T @ l_ic

    def triangulate_balanced(c_cur, R_cur, max_px_init=12.0, min_d=0.16, max_pts=1500):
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
                d = np.linalg.norm(Xc)
                if d < min_d or d > 7.0:
                    continue
                if proj_mode == "kb_exact":
                    if np.dot(Xc / d, o[3]) < 0.4:
                        continue
                    uv = ra.project_kb(Xc[None, :], K, D)[0]
                    err = np.hypot(uv[0] - o[1], uv[1] - o[2])
                elif proj_mode == "spherical":
                    xh = Xc / d
                    if np.dot(xh, o[3]) < 0.4:
                        continue
                    err = f_avg * np.linalg.norm(o[4] @ xh)
                else:
                    if Xc[2] < 0.16 or o[3][2] < 0.28:
                        continue
                    err = np.hypot(fx * (Xc[0] / Xc[2] - o[3][0] / o[3][2]),
                                   fy * (Xc[1] / Xc[2] - o[3][1] / o[3][2]))
                if err < max_px_init:
                    good_o.append((li, o[1], o[2], o[3], o[4]))
            if len(good_o) < 3:
                continue
            fset = [free_idx[li] for li, _, _, _, _ in good_o if free_idx[li] >= 0]
            if not fset:
                continue
            cand_X.append(X); cand_obs.append(good_o); cand_fset.append(fset)

        n_cand = len(cand_X)
        if n_cand == 0:
            return (np.zeros((0, 3)), np.zeros(0, np.int32), np.zeros(0, np.int32),
                    np.zeros((0, 2)), np.zeros((0, 3)), np.zeros((0, 2, 3)))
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
        oc, op, ouv, oray, oB = [], [], [], [], []
        for new_pid, orig_i in enumerate(chosen):
            for li, u, v, ray, B in cand_obs[orig_i]:
                oc.append(li); op.append(new_pid); ouv.append((u, v)); oray.append(ray); oB.append(B)
        return (X_arr, np.array(oc, np.int32), np.array(op, np.int32),
                np.array(ouv, np.float64), np.array(oray, np.float64), np.array(oB, np.float64))

    def add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dba_cur, dof, w_vel=8.0):
        a0 = a - win_start
        dg_off = L * dof
        dba_off = L * dof + 3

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

        # 2. Exact lever-arm triangular-preintegrated 300 Hz accelerometer factor!
        for t in range(L):
            li = a0 + t
            Rm_g = R_cur[li - 1] @ R_gc_T
            Rc_g = R_cur[li] @ R_gc_T
            Rp_g = R_cur[li + 1] @ R_gc_T
            ba_tot = b_a + dba_cur if use_delta_ba else b_a
            v_a = sgn * a_bar_w[li] - B_bar_w[li] @ ba_tot
            lever_dd = (Rm_g - 2.0 * Rc_g + Rp_g) @ l_ic
            a_w = Rc_g @ v_a + g_w + dg_cur
            r = (c_cur[li - 1] - 2.0 * c_cur[li] + c_cur[li + 1]) - lever_dd - a_w * dt2

            rn = np.linalg.norm(r)
            hub = min(1.0, (huber_acc_mps2 * dt2) / max(rn, 1e-12)) if huber_acc_mps2 > 0 else 1.0
            wa2 = (w_acc_imu * w_acc_imu) * hub

            blocks = []
            if t - 1 >= 0: blocks.append(((t - 1) * dof, np.eye(3)))
            blocks.append((t * dof, -2.0 * np.eye(3)))
            if t + 1 < L: blocks.append(((t + 1) * dof, np.eye(3)))
            blocks.append((dg_off, -dt2 * np.eye(3)))
            if use_delta_ba:
                blocks.append((dba_off, dt2 * (Rc_g @ B_bar_w[li])))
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

        # Priors on delta_g (sigma=1.0) and delta_ba (sigma=0.5)
        H_aug[dg_off:dg_off+3, dg_off:dg_off+3] += np.eye(3)
        g_aug[dg_off:dg_off+3] += dg_cur
        if use_delta_ba:
            H_aug[dba_off:dba_off+3, dba_off:dba_off+3] += (1.0 / 0.5**2) * np.eye(3)
            g_aug[dba_off:dba_off+3] += (1.0 / 0.5**2) * dba_cur

        # 3. Optional gyro-gated VGGT relative-displacement prior (ONLY in Hybrid Route E+ mode)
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

        # 4. Endpoint-bias-consistent gyro relative-rotation prior in 6-DoF mode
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

    def run_schur(c_cur, R_cur, dg_cur, dba_cur, X, obs_cam, obs_pt, obs_uv, obs_ray, obs_B, dof=3, n_iter=15, cauchy_px=2.0):
        n_pts = len(X)
        if n_pts < 10:
            return c_cur, R_cur, dg_cur, dba_cur, X, np.inf
        cam_fidx = free_idx[obs_cam]
        is_free_obs = cam_fidx >= 0
        lam = 1e-2
        n_c = L * dof
        c_px = cauchy_px * cauchy_scale
        obs_xn = obs_ray[:, 0] / np.maximum(obs_ray[:, 2], 1e-6)
        obs_yn = obs_ray[:, 1] / np.maximum(obs_ray[:, 2], 1e-6)

        for _ in range(n_iter):
            Rc_obs = R_cur[obs_cam]
            Xc = np.einsum("nji,nj->ni", Rc_obs, X[obs_pt] - c_cur[obs_cam])

            if proj_mode == "kb_exact":
                d = np.maximum(np.linalg.norm(Xc, axis=1), 0.05)
                cheir = ((Xc / d[:, None]) * obs_ray).sum(1)
                uv_pred, Jp = project_kb_with_jac(Xc, K, D)
                e = uv_pred - obs_uv
                r2 = e[:, 0] * e[:, 0] + e[:, 1] * e[:, 1]
                w = np.where((d > 0.12) & (cheir > 0.3), 1.0 / (1.0 + r2 / (c_px * c_px)), 0.0)
            elif proj_mode == "spherical":
                d = np.maximum(np.linalg.norm(Xc, axis=1), 0.05)
                xh = Xc / d[:, None]
                cheir = (xh * obs_ray).sum(1)
                e_raw = np.einsum("mij,mj->mi", obs_B, xh)
                e = f_avg * e_raw
                r2 = e[:, 0] * e[:, 0] + e[:, 1] * e[:, 1]
                w = np.where((d > 0.12) & (cheir > 0.3), 1.0 / (1.0 + r2 / (c_px * c_px)), 0.0)
                Jp = (f_avg / d)[:, None, None] * (obs_B - e_raw[:, :, None] * xh[:, None, :])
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
            dx_dba = dx_aug[n_c+3:n_c+6] if use_delta_ba else np.zeros(3)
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
            if use_delta_ba:
                dba_cur = dba_cur + np.clip(dx_dba, -0.5, 0.5)
            X = X + np.clip(dx_p, -0.2, 0.2)
            if np.max(np.abs(dx_c_2d[:, :3])) < 1e-4:
                break
            lam = max(lam * 0.7, 1e-4)

        Xc = np.einsum("nji,nj->ni", R_cur[obs_cam], X[obs_pt] - c_cur[obs_cam])
        uv_pred, _ = project_kb_with_jac(Xc, K, D)
        err_px = np.hypot(uv_pred[:, 0] - obs_uv[:, 0], uv_pred[:, 1] - obs_uv[:, 1])
        return c_cur, R_cur, dg_cur, dba_cur, X, float(np.median(err_px))

    X, oc, op, ouv, oray, oB = triangulate_balanced(c, R_C, max_px_init=12.0, min_d=0.16, max_pts=1500)
    c, R_C, delta_g, delta_ba, X, _ = run_schur(c, R_C, delta_g, delta_ba, X, oc, op, ouv, oray, oB, dof=3, n_iter=15, cauchy_px=2.5)
    X, oc, op, ouv, oray, oB = triangulate_balanced(c, R_C, max_px_init=5.5, min_d=0.16, max_pts=1500)
    c, R_C, delta_g, delta_ba, X, _ = run_schur(c, R_C, delta_g, delta_ba, X, oc, op, ouv, oray, oB, dof=3, n_iter=15, cauchy_px=1.8)
    X, oc, op, ouv, oray, oB = triangulate_balanced(c, R_C, max_px_init=4.0, min_d=0.16, max_pts=1500)
    c, R_C, delta_g, delta_ba, X, med_px = run_schur(c, R_C, delta_g, delta_ba, X, oc, op, ouv, oray, oB, dof=6, n_iter=20, cauchy_px=1.3)

    a0 = a - win_start
    return c[a0:a0 + L], R_C[a0:a0 + L], len(X), len(oc), med_px, delta_g, delta_ba


def test_kb_jacobian():
    K, D = ra.load_calib_640("B")
    rng = np.random.default_rng(7)
    pts = np.array([[0.8, -0.5, 0.15], [0.0, 0.0, 1.0], [-0.4, 0.7, 0.3], [1e-8, -1e-8, 0.8]])
    uv0, Jp_an = project_kb_with_jac(pts, K, D)
    Jp_fd = np.zeros_like(Jp_an)
    eps = 1e-7
    for k in range(3):
        dp = np.zeros((len(pts), 3)); dp[:, k] = eps
        up, _ = project_kb_with_jac(pts + dp, K, D)
        um, _ = project_kb_with_jac(pts - dp, K, D)
        Jp_fd[:, :, k] = (up - um) / (2 * eps)
    err = np.max(np.abs(Jp_an - Jp_fd))
    print(f"Exact Kannala-Brandt pixel Jacobian max abs err (incl. r=0 and theta=81 deg): {err:.3e}")
    assert err < 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-jacobians", action="store_true")
    ap.add_argument("--tag", default="e2_cpu")
    ap.add_argument("--proj", choices=["kb_exact", "spherical", "pinhole"], default="kb_exact")
    ap.add_argument("--vggt", choices=["none", "cached"], default="none")
    ap.add_argument("--gyro_klt", action="store_true")
    ap.add_argument("--aruco_mask", action="store_true")
    ap.add_argument("--gyro_mode", choices=["endpoint_bias", "orca_gyro"], default="endpoint_bias")
    ap.add_argument("--w_acc", type=float, default=260.0)
    ap.add_argument("--huber_acc", type=float, default=2.2)
    ap.add_argument("--cauchy_scale", type=float, default=1.0)
    ap.add_argument("--vggt_sigma", type=float, default=0.035)
    ap.add_argument("--no_rot_grav_jac", action="store_true")
    ap.add_argument("--no_delta_ba", action="store_true")
    ap.add_argument("--no_tgi", action="store_true")
    ap.add_argument("--min_ray_z", type=float, default=0.12)
    ap.add_argument("--td_cam_ms", type=float, default=0.0)
    args = ap.parse_args()

    if args.test_jacobians:
        test_kb_jacobian()
        re1.test_jacobians()
        return

    t_all = pq.read_table(ra.PARQUET)
    gAw_all = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
    gBw_all = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
    ps_all = np.stack(t_all["pose_source"].to_numpy())
    tgc_d = json.load(open(ORCA / "tgc_sampson.json"))
    Tgc_rig = {
        "A": (np.array(tgc_d["ep1_A"]["R_gc"]), np.array(tgc_d["ep1_A"]["t_gc_mm"]) / 1000.0),
        "B": (np.array(tgc_d["ep1_B"]["R_gc"]), np.array(tgc_d["ep1_B"]["t_gc_mm"]) / 1000.0),
    }

    print(f"=== ROUTE E-v2 ({args.tag}) | vggt={args.vggt} proj={args.proj} gyro_klt={args.gyro_klt} "
          f"aruco={args.aruco_mask} gyro={args.gyro_mode} w_acc={args.w_acc} cauchy_s={args.cauchy_scale} td_cam={args.td_cam_ms}ms ===")

    results = {}
    trajs_save = {}
    t_g0 = time.time()

    for ep, cfg in ra.EP_CFG.items():
        off, n = cfg["off"], cfg["n"]
        hold = np.zeros(n, dtype=bool)
        for a, b in cfg["hold"]: hold[a:b] = True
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
            _, _, R_rect, _, _ = rd.make_undistort_maps_clean(K, D, ra.MASK_X[grip])

            # Optional td_cam shift strictly on non-holdout anchor segments
            if abs(args.td_cam_ms) > 1e-6:
                p_G = p_G_ref.copy(); R_G = R_G_ref.copy()
                slerp_ref = Slerp(t_frames, Rot.from_matrix(R_G_ref))
                for k in range(1, n - 1):
                    nbr = k + 1 if args.td_cam_ms > 0 else k - 1
                    if non_hold[k] and non_hold[nbr]:
                        ts = t_frames[k] + args.td_cam_ms * 1e-3
                        frac = (ts - t_frames[k]) / (t_frames[nbr] - t_frames[k])
                        p_G[k] = (1.0 - frac) * p_G_ref[k] + frac * p_G_ref[nbr]
                        R_G[k] = slerp_ref(ts).as_matrix()
                for a, b_end in cfg["hold"]:
                    frac_step = (args.td_cam_ms * 1e-3) / float(np.median(np.diff(t_frames)))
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

            R_G_est, dR_g_steps, td, R_gi, b_g, _ = re1.fit_gyro_robust_and_endpoint_bias(
                R_G, t_imu, gyro, t_frames, non_hold, cfg["hold"], mode=args.gyro_mode
            )
            dR_cam_gyro = np.einsum("ji,njk,kl->nil", R_gc, dR_g_steps, R_gc)
            a_bar_g, B_bar_g, dt, clip_flag = re1.preintegrate_accel_body_triangular(t_imu, gyro, acc, t_frames, td, b_g, R_gi)
            sgn, b_a, g_w, t_gi, acc_med = re1.fit_accel_lever_model(p_G, R_G, a_bar_g, B_bar_g, dt, non_hold, clip_flag)
            if args.no_tgi:
                t_gi = np.zeros(3)
            l_ic = t_gc - t_gi

            R_C_prior = np.einsum("nij,jk->nik", R_G_est, R_gc)
            R_C_virt_prior = np.einsum("nij,kj->nik", R_C_prior, R_rect)
            c_known = p_G + np.einsum("nij,j->ni", R_G, t_gc)
            frames = ra.load_video_gray(grip, off, n)
            print(f"\n--- {ep} Gripper {grip} (l_ic={np.round(l_ic*1000,1)} mm, acc_med={acc_med:.2f} m/s^2) ---")

            p_full = p_G_ref.copy()
            win_recs, all_errs, all_rot_errs = [], [], []
            for (a, b_end) in cfg["hold"]:
                t_w = time.time()
                ws, we = max(0, a - 120), min(n, b_end + 120)
                tracks = build_tracks_v2(
                    frames, ws, we, K, D, ra.MASK_X[grip], R_C_prior, dR_cam_gyro,
                    use_gyro_klt=args.gyro_klt, use_aruco_mask=args.aruco_mask, min_ray_z=args.min_ray_z
                )
                if args.vggt == "cached":
                    pre = [f for f in range(max(0, a - 45), a, 5) if non_hold[f]]
                    if a - 1 not in pre and non_hold[a - 1]: pre.append(a - 1)
                    post = [f for f in range(b_end, min(n, b_end + 45), 5) if non_hold[f]]
                    if b_end not in post and non_hold[b_end]: post.insert(0, b_end)
                    mid = list(range(a, b_end, 3))
                    if b_end - 1 not in mid: mid.append(b_end - 1)
                    idx_all = pre + mid + post
                    is_anc_v = np.array([True]*len(pre) + [False]*len(mid) + [True]*len(post))
                    z = np.load(VGGT_CACHE / f"vggt_{ep}_{grip}_{a}_{b_end}.npz")
                    c_vggt_150, _, _, v_rot_dis_150 = rd.align_vggt_with_gyro(
                        z["c_vggt"], z["R_cw_vggt"], R_C_virt_prior[idx_all],
                        c_known[np.array(idx_all)[is_anc_v]], is_anc_v, idx_all, a, b_end, c_known
                    )
                    c_init_150 = c_vggt_150
                else:
                    c_vggt_150, v_rot_dis_150 = None, None
                    c_init_150 = init_cpu_pnp_smooth(tracks, a, b_end, non_hold, c_known, R_C_prior, K, D)

                c_opt, R_C_opt, n_pts, n_obs, med_px, dg, dba = solve_vi_ba_v2(
                    tracks, a, b_end, ws, we, non_hold, c_known, R_C_prior, dR_cam_gyro,
                    a_bar_g, B_bar_g, R_gc, sgn, b_a, g_w, l_ic, dt, K, D,
                    c_init_150=c_init_150, c_vggt_150=c_vggt_150, vggt_rot_dis_150=v_rot_dis_150,
                    vggt_step_sigma_m=args.vggt_sigma, proj_mode=args.proj, w_acc_imu=args.w_acc,
                    huber_acc_mps2=args.huber_acc, use_rot_grav_jac=(not args.no_rot_grav_jac),
                    use_delta_ba=(not args.no_delta_ba), cauchy_scale=args.cauchy_scale
                )
                R_G_opt = np.einsum("nij,kj->nik", R_C_opt, R_gc)
                p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, t_gc)
                if abs(args.td_cam_ms) > 1e-6:
                    p_ext = np.vstack([p_G[a - 1:a], p_G_opt, p_G[b_end:b_end + 1]])
                    t_ext = t_frames[a - 1:b_end + 1] + args.td_cam_ms * 1e-3
                    p_G_opt = np.column_stack([np.interp(t_frames[a:b_end], t_ext, p_ext[:, ax]) for ax in range(3)])
                p_full[a:b_end] = p_G_opt

                err_mm = np.linalg.norm(p_G_opt - p_G_ref[a:b_end], axis=1) * 1000.0
                dR = R_G_opt.swapaxes(1, 2) @ R_G_ref[a:b_end]
                rot_err = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
                all_errs.append(err_mm); all_rot_errs.append(rot_err)
                dt_s = time.time() - t_w
                rec = {
                    "win": [a, b_end], "dt_s": round(dt_s, 1),
                    "n_pts": n_pts, "n_obs": n_obs, "reproj_med_px": round(med_px, 2),
                    "mean_mm": float(np.mean(err_mm)), "rms_mm": float(np.sqrt(np.mean(err_mm**2))),
                    "med_mm": float(np.median(err_mm)), "p90_mm": float(np.percentile(err_mm, 90)),
                    "max_mm": float(np.max(err_mm)), "rot_med_deg": float(np.median(rot_err)),
                }
                win_recs.append(rec)
                print(f"  win [{a:4d},{b_end:4d}) ({dt_s:4.1f}s, {n_pts:4d}pts, {med_px:.2f}px): "
                      f"mean={rec['mean_mm']:5.1f} rms={rec['rms_mm']:5.1f} med={rec['med_mm']:5.1f} "
                      f"p90={rec['p90_mm']:5.1f} max={rec['max_mm']:5.1f} mm | rot={rec['rot_med_deg']:.2f} deg")

            sp = np.linalg.norm(np.diff(p_full, axis=0), axis=1) * 30.0
            n_tele = int((sp > 3.0).sum()); peak_sp = float(sp.max())
            cat = np.concatenate(all_errs); cat_r = np.concatenate(all_rot_errs)
            arm_rec = {
                "holdout_mean_mm": float(np.mean(cat)), "holdout_rms_mm": float(np.sqrt(np.mean(cat**2))),
                "holdout_med_mm": float(np.median(cat)), "holdout_p90_mm": float(np.percentile(cat, 90)),
                "holdout_max_mm": float(np.max(cat)), "holdout_rot_med_deg": float(np.median(cat_r)),
                "teleports_gt_3mps": n_tele, "peak_speed_mps": round(peak_sp, 3), "windows": win_recs,
            }
            results[f"{ep}_{grip}"] = arm_rec
            trajs_save[f"{ep}_{grip}_est"] = p_full
            trajs_save[f"{ep}_{grip}_ref"] = p_G_ref
            print(f"  >>> {ep} {grip} ({args.tag}): mean={arm_rec['holdout_mean_mm']:.2f} | RMS={arm_rec['holdout_rms_mm']:.2f} | "
                  f"med={arm_rec['holdout_med_mm']:.2f} | rot={arm_rec['holdout_rot_med_deg']:.2f} deg | tele={n_tele}")

    arms = ["ep1_A", "ep1_B", "ep2_A", "ep2_B"]
    means = [results[k]["holdout_mean_mm"] for k in arms]
    rmss = [results[k]["holdout_rms_mm"] for k in arms]
    meds = [results[k]["holdout_med_mm"] for k in arms]
    all_w_means = [w["mean_mm"] for k in arms for w in results[k]["windows"]]
    all_w_rms2 = [w["rms_mm"] ** 2 for k in arms for w in results[k]["windows"]]
    summary = {
        "tag": args.tag, "args": vars(args), "runtime_s": round(time.time() - t_g0, 1),
        "four_arm_mean_mm": float(np.mean(means)), "four_arm_rms_mm": float(np.mean(rmss)),
        "four_arm_med_mm": float(np.mean(meds)),
        "pooled_1800_mean_mm": float(np.mean(all_w_means)),
        "pooled_1800_rms_mm": float(np.sqrt(np.mean(all_w_rms2))),
        "wins_lt_20": sum(1 for x in all_w_means if x < 20.0),
        "best_win_mm": float(min(all_w_means)),
        "total_teleports": sum(results[k]["teleports_gt_3mps"] for k in arms),
    }
    results["_summary"] = summary
    print(f"\n================ ROUTE E-v2 ({args.tag}) OVERALL ({summary['runtime_s']}s CPU) ================")
    print(f"  4-arm mean-of-mean: {summary['four_arm_mean_mm']:.2f} mm  ({[round(x, 2) for x in means]})")
    print(f"  Pooled 1,800fr:     {summary['pooled_1800_mean_mm']:.2f} mm  (RMS {summary['pooled_1800_rms_mm']:.2f} mm)")
    print(f"  4-arm true RMS:     {summary['four_arm_rms_mm']:.2f} mm  |  4-arm med: {summary['four_arm_med_mm']:.2f} mm")
    print(f"  Windows < 20 mm:    {summary['wins_lt_20']}/12  |  Best win: {summary['best_win_mm']:.2f} mm  |  Teleports: {summary['total_teleports']}")
    json.dump(results, open(OUT / f"route_e2_{args.tag}.json", "w"), indent=2)
    np.savez_compressed(OUT / f"trajs_e2_{args.tag}.npz", **trajs_save)


if __name__ == "__main__":
    main()
