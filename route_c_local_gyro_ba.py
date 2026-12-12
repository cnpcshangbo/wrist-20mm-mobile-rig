#!/usr/bin/env python3
"""Route C: Local-Window Gyro-Visual Bundle Adjustment (Exact Vectorized Schur Complement)
with KLT (30 fps continuous) + SIFT (wide-baseline revisit) tracks and Sampson-calibrated T_gc.

100% Zero-Leakage Protocol:
  - Calibration of T_gc (R_gc, t_gc), gyro (td, R_gi, bias) uses ONLY non-holdout frames (~hold & ps==1).
  - For each holdout window [a, b), ONLY local anchor frames in [a-120, a) U [b, b+120) with (~hold & ps==1)
    are fixed at their known poses; holdout frames [a, b) use ONLY masked wrist images (x < mask_x) + 300 Hz gyro.
  - Because anchors are local (±4 s), episode-scale head-VO drift is completely eliminated!
"""
import json, sys, time
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
import route_a_wrist_map_pnp as ra

# Output dir comes from route_a_wrist_map_pnp (WRIST_OUT_DIR env var,
# default: the directory containing this file).
OUT_DIR = ra.OUT_DIR


def build_local_tracks(frames, win_start, win_end, K, D, mask_x, R_C_prior):
    """Build dense 30 fps KLT tracks + SIFT revisit tracks within [win_start, win_end).
    Returns list of tracks, where each track is a list of (fi, x_n, y_n, ray) with ray[2] > 0.25.
    All pixel coordinates are strictly inside x < mask_x (masked out gripper/cube)."""
    mask = np.zeros((400, 640), dtype=np.uint8)
    mask[:, :mask_x] = 255
    mask[:8, :] = 0; mask[-8:, :] = 0; mask[:, :8] = 0

    # --- 1. Continuous 30 fps Forward-Backward KLT tracks ---
    klt_params = dict(winSize=(21, 21), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    active = {}  # tid -> list of (fi, u, v)
    finished = []
    next_tid = 0

    def detect_new(img, cur_pts, max_n=280):
        m = mask.copy()
        for pt in cur_pts:
            cv2.circle(m, (int(round(pt[0])), int(round(pt[1]))), 10, 0, -1)
        need = max_n - len(cur_pts)
        if need <= 10:
            return []
        corners = cv2.goodFeaturesToTrack(img, maxCorners=need, qualityLevel=0.01,
                                          minDistance=10, mask=m, blockSize=5)
        if corners is None:
            return []
        return corners.reshape(-1, 2)

    for fi in range(win_start, win_end):
        im = frames[fi]
        if fi > win_start and len(active) > 0:
            tids = list(active.keys())
            p0 = np.array([active[t][-1][1:] for t in tids], dtype=np.float32).reshape(-1, 1, 2)
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(frames[fi - 1], im, p0, None, **klt_params)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(im, frames[fi - 1], p1, None, **klt_params)
            fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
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
            cur_pts = [active[t][-1][1:] for t in active]
            new_c = detect_new(im, cur_pts, max_n=280)
            for u, v in new_c:
                active[next_tid] = [(fi, float(u), float(v))]
                next_tid += 1

    for tr in active.values():
        if len(tr) >= 5:
            finished.append(tr)

    # Convert KLT tracks to normalized coords (subsampled every 2 frames if long, keeping endpoints)
    tracks = []
    for tr in finished:
        # Subsample dense 30fps KLT tracks to every 2nd frame + endpoints to keep BA super fast & balanced
        if len(tr) > 12:
            sub = tr[::2]
            if sub[-1][0] != tr[-1][0]:
                sub.append(tr[-1])
        else:
            sub = tr
        pts = np.array([[u, v] for _, u, v in sub], dtype=np.float64)
        rays = ra.undistort_kb_rays(pts, K, D)
        ok = rays[:, 2] > 0.28
        if ok.sum() < 4:
            continue
        obs = [(sub[i][0], rays[i, 0] / rays[i, 2], rays[i, 1] / rays[i, 2], rays[i])
               for i in range(len(sub)) if ok[i]]
        tracks.append(obs)

    # --- 2. SIFT revisit tracks across keyframes (every 5th frame) ---
    sift = cv2.SIFT_create(nfeatures=900)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    kf_idx = list(range(win_start, win_end, 5))
    feats = {}
    for fi in kf_idx:
        kps, desc = sift.detectAndCompute(frames[fi], mask)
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
    # Match every keyframe pair whose prior camera orientation is within 45 deg!
    R_kf = np.array([R_C_prior[fi] for fi in kfv])
    for i in range(nk):
        dR = R_kf[i].T @ R_kf
        angs = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
        # Sequential neighbors + up to 8 revisit partners across the window
        cands = set()
        for s in (1, 2, 4, 8):
            if i + s < nk:
                cands.add(i + s)
        # Revisit partners across pre/hold/post
        rev = [j for j in range(i + 10, nk) if angs[j] < 45.0]
        if len(rev) > 10:
            rev = [rev[k] for k in np.linspace(0, len(rev) - 1, 10).astype(int)]
        cands.update(rev)
        f1 = kfv[i]
        r1, d1 = feats[f1]
        for j in sorted(cands):
            f2 = kfv[j]
            r2, d2 = feats[f2]
            ms = bf.knnMatch(d1, d2, k=2)
            good = [m for m, nn in ms if m.distance < 0.72 * nn.distance and r1[m.queryIdx, 2] > 0.28 and r2[m.trainIdx, 2] > 0.28]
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
            for m, ok in zip(good, inl.ravel().astype(bool)):
                if ok:
                    union((f1, m.queryIdx), (f2, m.trainIdx))

    sift_groups = {}
    for node in list(parent.keys()):
        sift_groups.setdefault(find(node), []).append(node)
    n_sift_tr = 0
    for nodes in sift_groups.values():
        by_f = {}
        for fi, ki in nodes:
            if fi not in by_f:
                by_f[fi] = ki
        if len(by_f) < 3:
            continue
        obs = []
        for fi, ki in sorted(by_f.items()):
            ray = feats[fi][0][ki]
            obs.append((fi, ray[0] / ray[2], ray[1] / ray[2], ray))
        tracks.append(obs)
        n_sift_tr += 1

    return tracks, len(tracks) - n_sift_tr, n_sift_tr


def triangulate_track_vec(centers, dirs):
    I = np.eye(3)
    P = I[None, :, :] - dirs[:, :, None] * dirs[:, None, :]
    A = P.sum(axis=0)
    if np.linalg.cond(A) > 1e5:
        return None
    b = np.einsum("nij,nj->i", P, centers)
    return np.linalg.solve(A, b)


def solve_local_ba_window(tracks, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior, dR_cam_gyro, fx, fy):
    """Exact Vectorized Schur-Complement Local Window BA.
    Stage 1: Known-rotation 3D camera-center + 3D point BA (pure translation, immune to rot-trans drift).
    Stage 2: Full 6-DoF (rot + trans) + 3D point BA with tight gyro relative-rotation factors (0.15 deg).
    """
    L = b_end - a
    n_win = win_end - win_start
    # Map global frame fi -> local index 0..n_win-1; free camera index 0..L-1 (or -1 if fixed anchor)
    R_C = R_C_prior[win_start:win_end].copy()
    c = c_known[win_start:win_end].copy()
    # Initialize holdout centers linearly between a-1 and b_end
    c_start = c_known[a - 1]
    c_end = c_known[b_end]
    for i in range(L):
        frac = (i + 1) / float(L + 1)
        c[a - win_start + i] = (1.0 - frac) * c_start + frac * c_end

    # Map holdout frames to free idx 0..L-1; anchors to -1
    free_idx = np.full(n_win, -1, dtype=np.int32)
    for i in range(L):
        free_idx[a - win_start + i] = i

    # --- Initialize holdout centers using anchor-triangulated 3D points (2-pt RANSAC) ---
    anc_pts_by_f = {fi: [] for fi in range(a, b_end)}
    for tr in tracks:
        anc_obs = [o for o in tr if is_anchor[o[0]]]
        if len(anc_obs) < 2:
            continue
        cs = np.array([c_known[o[0]] for o in anc_obs])
        ds = np.array([R_C_prior[o[0]] @ o[3] for o in anc_obs])
        dots = np.clip(ds @ ds.T, -1, 1)
        if np.degrees(np.arccos(dots.min())) < 3.0:
            continue
        X = triangulate_track_vec(cs, ds)
        if X is None:
            continue
        # Verify anchor reprojection
        ok_cnt = 0
        for o in anc_obs:
            Xc = R_C_prior[o[0]].T @ (X - c_known[o[0]])
            if Xc[2] < 0.10 or Xc[2] > 8.0:
                continue
            ex = fx * (Xc[0] / Xc[2] - o[1])
            ey = fy * (Xc[1] / Xc[2] - o[2])
            if np.hypot(ex, ey) < 3.0:
                ok_cnt += 1
        if ok_cnt < 2:
            continue
        for o in tr:
            if a <= o[0] < b_end:
                anc_pts_by_f[o[0]].append((o[1], o[2], o[3], X))

    # Quick 2-pt RANSAC initialization per holdout frame where anchor points are visible
    rng = np.random.default_rng(0)
    init_obs_c = np.zeros((L, 3))
    init_obs_w = np.zeros(L)
    for i in range(L):
        fi = a + i
        plist = anc_pts_by_f[fi]
        if len(plist) < 5:
            continue
        xn_arr = np.array([p[0] for p in plist])
        yn_arr = np.array([p[1] for p in plist])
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
            vz = Xc[:, 2] > 0.08
            if vz.sum() <= best_cnt:
                continue
            err = np.hypot(fx * (Xc[vz, 0] / Xc[vz, 2] - xn_arr[vz]),
                           fy * (Xc[vz, 1] / Xc[vz, 2] - yn_arr[vz]))
            cnt = int((err < 5.0).sum())
            if cnt > best_cnt:
                best_cnt = cnt; best_c = cc
        if best_c is not None and best_cnt >= 5:
            init_obs_c[i] = best_c
            init_obs_w[i] = min(best_cnt, 30) / 10.0

    if (init_obs_w > 0).any():
        c_init_sm = ra.smooth_window_positions(init_obs_c, init_obs_w, c_start, c_end, lam_vel=0.2, lam_acc=15.0)
        c[a - win_start:b_end - win_start] = c_init_sm

    # --- Build BA observation arrays from all tracks (anchors + holdout) ---
    def triangulate_all(c_cur, R_cur, max_px_init=12.0):
        obs_cam, obs_pt, obs_xn, obs_yn = [], [], [], []
        X_list = []
        for tr in tracks:
            # Keep only observations in anchors or holdout
            valid_o = [o for o in tr if is_anchor[o[0]] or (a <= o[0] < b_end)]
            if len(valid_o) < 3:
                continue
            # Must touch at least one holdout frame (anchor-only points don't constrain holdout!)
            if not any(a <= o[0] < b_end for o in valid_o):
                continue
            lidx = [o[0] - win_start for o in valid_o]
            cs = c_cur[lidx]
            ds = np.array([R_cur[li] @ o[3] for li, o in zip(lidx, valid_o)])
            dots = np.clip(ds @ ds.T, -1, 1)
            if np.degrees(np.arccos(dots.min())) < 2.0:
                continue
            X = triangulate_track_vec(cs, ds)
            if X is None or not np.all(np.isfinite(X)):
                continue
            good_o = []
            for li, o in zip(lidx, valid_o):
                Xc = R_cur[li].T @ (X - c_cur[li])
                if Xc[2] < 0.10 or Xc[2] > 6.0:
                    continue
                ex = fx * (Xc[0] / Xc[2] - o[1])
                ey = fy * (Xc[1] / Xc[2] - o[2])
                if np.hypot(ex, ey) < max_px_init:
                    good_o.append((li, o[1], o[2]))
            if len(good_o) < 3:
                continue
            if not any(free_idx[li] >= 0 for li, _, _ in good_o):
                continue
            pid = len(X_list)
            X_list.append(X)
            for li, xn, yn in good_o:
                obs_cam.append(li)
                obs_pt.append(pid)
                obs_xn.append(xn)
                obs_yn.append(yn)
        return (np.array(X_list, dtype=np.float64),
                np.array(obs_cam, dtype=np.int32),
                np.array(obs_pt, dtype=np.int32),
                np.array(obs_xn, dtype=np.float64),
                np.array(obs_yn, dtype=np.float64))

    # Build smoothness Hessian H_smooth on free camera centers c[0..L-1] (in meters)
    # 2nd-diff weight: 10 mm acceleration kink = 1 px residual => w_acc = 1 / 0.01 = 100.0
    def add_smooth_prior(H_cc, g_c, c_cur, dof, w_vel=20.0, w_acc=120.0):
        # Free frames are at local indices a0 .. a0 + L - 1, with fixed c[a0-1] and c[a0+L]
        a0 = a - win_start
        # 1st diff: c[t+1] - c[t] for t = -1 .. L-1
        for t in range(-1, L):
            p_i = c_cur[a0 + t]
            p_j = c_cur[a0 + t + 1]
            r = p_j - p_i  # want 0
            wv2 = w_vel * w_vel
            if 0 <= t < L:
                si = t * dof
                for k in range(3):
                    H_cc[si + k, si + k] += wv2
                    g_c[si + k] += wv2 * (-r[k])
            if 0 <= t + 1 < L:
                sj = (t + 1) * dof
                for k in range(3):
                    H_cc[sj + k, sj + k] += wv2
                    g_c[sj + k] += wv2 * (r[k])
            if 0 <= t < L and 0 <= t + 1 < L:
                si, sj = t * dof, (t + 1) * dof
                for k in range(3):
                    H_cc[si + k, sj + k] -= wv2
                    H_cc[sj + k, si + k] -= wv2
        # 2nd diff: c[t-1] - 2 c[t] + c[t+1] for t = 0 .. L-1
        wa2 = w_acc * w_acc
        for t in range(L):
            r = c_cur[a0 + t - 1] - 2.0 * c_cur[a0 + t] + c_cur[a0 + t + 1]
            terms = [(t - 1, 1.0), (t, -2.0), (t + 1, 1.0)]
            for i1, k1 in terms:
                if 0 <= i1 < L:
                    s1 = i1 * dof
                    for ax in range(3):
                        g_c[s1 + ax] += wa2 * k1 * r[ax]
                    for i2, k2 in terms:
                        if 0 <= i2 < L:
                            s2 = i2 * dof
                            for ax in range(3):
                                H_cc[s1 + ax, s2 + ax] += wa2 * k1 * k2

    def add_gyro_prior(H_cc, g_c, R_cur, sigma_deg=0.15):
        """Add relative gyro rotation factors between consecutive frames (a-1 .. b_end) in 6-DoF mode.
        Free vars per frame: [c(0..2), dtheta(3..5)]."""
        w2 = (1.0 / np.radians(sigma_deg)) ** 2
        a0 = a - win_start
        # For step k from a-1 to b_end-1 (L+1 steps): R_pred = R[k] @ dR_gyro[k], r = log(R_pred^T R[k+1])
        for step in range(-1, L):
            li0 = a0 + step
            li1 = a0 + step + 1
            fi0 = win_start + li0
            dR_g = dR_cam_gyro[fi0]
            R_err = (R_cur[li0] @ dR_g).T @ R_cur[li1]
            r = Rot.from_matrix(R_err).as_rotvec()  # (3,)
            # First-order: d(r)/d(th1) = +I, d(r)/d(th0) = -dR_g^T (since R0(I+[th0]x) dR_g = R0 dR_g (I + [dR_g^T th0]x))
            J0 = -dR_g.T
            J1 = np.eye(3)
            if 0 <= step < L:
                s0 = step * 6 + 3
                H_cc[s0:s0+3, s0:s0+3] += w2 * (J0.T @ J0)
                g_c[s0:s0+3] += w2 * (J0.T @ r)
            if 0 <= step + 1 < L:
                s1 = (step + 1) * 6 + 3
                H_cc[s1:s1+3, s1:s1+3] += w2 * (J1.T @ J1)
                g_c[s1:s1+3] += w2 * (J1.T @ r)
            if 0 <= step < L and 0 <= step + 1 < L:
                s0 = step * 6 + 3
                s1 = (step + 1) * 6 + 3
                H_cc[s0:s0+3, s1:s1+3] += w2 * (J0.T @ J1)
                H_cc[s1:s1+3, s0:s0+3] += w2 * (J1.T @ J0)

    def run_schur_ba(c_cur, R_cur, X, obs_cam, obs_pt, obs_xn, obs_yn, dof=3, n_iter=20, cauchy_px=2.0):
        n_pts = len(X)
        if n_pts < 10:
            return c_cur, R_cur, X, np.inf
        cam_fidx = free_idx[obs_cam]  # -1 for anchor, 0..L-1 for free
        is_free_obs = cam_fidx >= 0
        lam = 1e-2

        for it in range(n_iter):
            # Forward projection
            Rc_obs = R_cur[obs_cam]  # (M, 3, 3)
            cc_obs = c_cur[obs_cam]  # (M, 3)
            diff = X[obs_pt] - cc_obs  # (M, 3)
            Xc = np.einsum("nji,nj->ni", Rc_obs, diff)  # (M, 3)
            z = np.maximum(Xc[:, 2], 0.05)
            inv_z = 1.0 / z
            inv_z2 = inv_z * inv_z
            ex = fx * (Xc[:, 0] * inv_z - obs_xn)
            ey = fy * (Xc[:, 1] * inv_z - obs_yn)
            e = np.stack([ex, ey], axis=1)  # (M, 2)
            r2 = ex * ex + ey * ey
            # Cauchy weight (redescending M-estimator -> kills moving objects!)
            w = 1.0 / (1.0 + r2 / (cauchy_px * cauchy_px))
            w = np.where(Xc[:, 2] > 0.08, w, 0.0)

            # Analytical projection Jacobian J_proj: (M, 2, 3)
            Jp = np.zeros((len(obs_cam), 2, 3), dtype=np.float64)
            Jp[:, 0, 0] = fx * inv_z
            Jp[:, 0, 2] = -fx * Xc[:, 0] * inv_z2
            Jp[:, 1, 1] = fy * inv_z
            Jp[:, 1, 2] = -fy * Xc[:, 1] * inv_z2

            # J_X = Jp @ R_C^T: (M, 2, 3)
            J_X = np.einsum("mij,mkj->mik", Jp, Rc_obs)  # since (R^T)_{jk} = R_{kj}
            # J_c = -J_X
            J_c = -J_X

            # Point blocks: H_pp (n_pts, 3, 3), g_p (n_pts, 3)
            wJ_X = w[:, None, None] * J_X
            H_pp_obs = np.einsum("mij,mik->mjk", wJ_X, J_X)  # (M, 3, 3)
            g_p_obs = np.einsum("mij,mi->mj", wJ_X, e)        # (M, 3)
            H_pp = np.zeros((n_pts, 3, 3), dtype=np.float64)
            g_p = np.zeros((n_pts, 3), dtype=np.float64)
            np.add.at(H_pp, obs_pt, H_pp_obs)
            np.add.at(g_p, obs_pt, g_p_obs)
            # Damping on point blocks
            H_pp[:, 0, 0] += lam + 1e-4
            H_pp[:, 1, 1] += lam + 1e-4
            H_pp[:, 2, 2] += lam + 1e-4
            H_pp_inv = np.linalg.inv(H_pp)  # (n_pts, 3, 3) vectorized!

            # Camera blocks & cross terms (ONLY for free observations!)
            f_mask = is_free_obs
            f_cam = cam_fidx[f_mask]
            f_pt = obs_pt[f_mask]
            f_w = w[f_mask]
            f_e = e[f_mask]
            f_JX = J_X[f_mask]

            if dof == 3:
                f_Jcam = J_c[f_mask]  # (Mf, 2, 3)
            else:
                # J_rot = Jp @ [Xc]_x: [Xc]_x = [[0,-z,y],[z,0,-x],[-y,x,0]]
                Xc_f = Xc[f_mask]
                Jp_f = Jp[f_mask]
                skew = np.zeros((len(Xc_f), 3, 3), dtype=np.float64)
                skew[:, 0, 1] = -Xc_f[:, 2]; skew[:, 0, 2] = Xc_f[:, 1]
                skew[:, 1, 0] = Xc_f[:, 2];  skew[:, 1, 2] = -Xc_f[:, 0]
                skew[:, 2, 0] = -Xc_f[:, 1]; skew[:, 2, 1] = Xc_f[:, 0]
                J_rot = np.einsum("mij,mjk->mik", Jp_f, skew)
                f_Jcam = np.concatenate([J_c[f_mask], J_rot], axis=2)  # (Mf, 2, 6)

            wf_Jcam = f_w[:, None, None] * f_Jcam
            H_cc_diag = np.zeros((L, dof, dof), dtype=np.float64)
            g_c_arr = np.zeros((L, dof), dtype=np.float64)
            np.add.at(H_cc_diag, f_cam, np.einsum("mij,mik->mjk", wf_Jcam, f_Jcam))
            np.add.at(g_c_arr, f_cam, np.einsum("mij,mi->mj", wf_Jcam, f_e))

            # Build full (L*dof, L*dof) reduced camera Hessian via sparse-point Schur complement!
            # H_cp_obs: (Mf, dof, 3)
            H_cp_obs = np.einsum("mij,mik->mjk", wf_Jcam, f_JX)
            # Group by point to compute H_cp @ H_pp_inv @ H_pc cleanly:
            # Even faster: build dense (L*dof, n_pts*3)? No, Mf ~ 15,000, n_pts ~ 800, L*dof <= 900.
            # Notice: let B_m = H_cp_obs[m] @ H_pp_inv[f_pt[m]] (Mf, dof, 3) -> scatter into (L*dof, n_pts, 3)?
            # Wait: (L*dof, 3*n_pts) is only 900 x 2400 = 2.1M floats = 17 MB! One BLAS matmul takes 2 ms!!
            H_cp_dense = np.zeros((L, dof, n_pts, 3), dtype=np.float64)
            # Wait: 150*6*800*3 = 2.16M floats = 17 MB! Super tiny!
            # Wait: if n_pts > 1500, cap or reshape cleanly:
            H_cp_mat = H_cp_dense.reshape(L * dof, n_pts * 3)
            # Vectorized scatter!
            row_base = f_cam * dof
            col_base = f_pt * 3
            for r_off in range(dof):
                for c_off in range(3):
                    np.add.at(H_cp_mat, (row_base + r_off, col_base + c_off), H_cp_obs[:, r_off, c_off])

            # Multiply H_cp @ H_pp_inv blockwise: reshape (L*dof, n_pts, 3)
            H_cp_3d = H_cp_mat.reshape(L * dof, n_pts, 3)
            Y_3d = np.einsum("kni,nij->knj", H_cp_3d, H_pp_inv)  # (L*dof, n_pts, 3)
            S_mat = Y_3d.reshape(L * dof, n_pts * 3) @ H_cp_mat.T  # ONE BLAS GEMM!
            rhs_schur = np.einsum("kni,ni->k", Y_3d, g_p)

            H_cc = np.zeros((L * dof, L * dof), dtype=np.float64)
            for ci in range(L):
                H_cc[ci*dof:(ci+1)*dof, ci*dof:(ci+1)*dof] = H_cc_diag[ci]
            g_c = g_c_arr.ravel()

            # Add smoothness & gyro priors!
            add_smooth_prior(H_cc, g_c, c_cur, dof, w_vel=15.0, w_acc=100.0)
            if dof == 6:
                add_gyro_prior(H_cc, g_c, R_cur, sigma_deg=0.15)

            # Reduced system: (H_cc - S_mat + lam I) dx_c = -(g_c - rhs_schur)
            A_red = H_cc - S_mat
            A_red[np.diag_indices_from(A_red)] += lam + 1e-3
            b_red = -(g_c - rhs_schur)
            try:
                dx_c = np.linalg.solve(A_red, b_red)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue

            # Back-substitute for dx_p: (n_pts, 3)
            H_pc_dxc = (H_cp_mat.T @ dx_c).reshape(n_pts, 3)
            dx_p = -np.einsum("nij,nj->ni", H_pp_inv, g_p + H_pc_dxc)

            # Clamp step for stability
            dx_c_2d = dx_c.reshape(L, dof)
            dc_norm = np.linalg.norm(dx_c_2d[:, :3], axis=1)
            scale_c = np.where(dc_norm > 0.08, 0.08 / np.maximum(dc_norm, 1e-9), 1.0)
            dx_c_2d[:, :3] *= scale_c[:, None]
            if dof == 6:
                dr_norm = np.linalg.norm(dx_c_2d[:, 3:6], axis=1)
                scale_r = np.where(dr_norm > 0.05, 0.05 / np.maximum(dr_norm, 1e-9), 1.0)
                dx_c_2d[:, 3:6] *= scale_r[:, None]

            # Apply update
            a0 = a - win_start
            c_cur[a0:a0 + L] += dx_c_2d[:, :3]
            if dof == 6:
                for ci in range(L):
                    R_cur[a0 + ci] = R_cur[a0 + ci] @ Rot.from_rotvec(dx_c_2d[ci, 3:6]).as_matrix()
            X = X + np.clip(dx_p, -0.2, 0.2)

            if np.max(np.abs(dx_c_2d[:, :3])) < 1e-4:
                break
            lam = max(lam * 0.7, 1e-4)

        # Final median reprojection error
        diff = X[obs_pt] - c_cur[obs_cam]
        Xc = np.einsum("nji,nj->ni", R_cur[obs_cam], diff)
        z = np.maximum(Xc[:, 2], 0.05)
        err_px = np.hypot(fx * (Xc[:, 0] / z - obs_xn), fy * (Xc[:, 1] / z - obs_yn))
        return c_cur, R_cur, X, float(np.median(err_px))

    # Stage 1: Triangulate + Known-rotation 3-DoF BA (2 rounds: coarse -> tight re-triangulation!)
    X, obs_cam, obs_pt, obs_xn, obs_yn = triangulate_all(c, R_C, max_px_init=15.0)
    if len(X) > 1200:
        # Keep top 1200 points by observation count to keep memory/time tiny
        counts = np.bincount(obs_pt, minlength=len(X))
        keep_ids = np.argsort(-counts)[:1200]
        keep_set = np.zeros(len(X), dtype=bool); keep_set[keep_ids] = True
        remap = np.full(len(X), -1, dtype=np.int32); remap[keep_ids] = np.arange(len(keep_ids))
        m = keep_set[obs_pt]
        X = X[keep_ids]; obs_cam = obs_cam[m]; obs_pt = remap[obs_pt[m]]; obs_xn = obs_xn[m]; obs_yn = obs_yn[m]

    c, R_C, X, med1 = run_schur_ba(c, R_C, X, obs_cam, obs_pt, obs_xn, obs_yn, dof=3, n_iter=20, cauchy_px=2.5)

    # Stage 2: Re-triangulate with improved c, prune dynamic outliers (> 5 px), run full 6-DoF Gyro-Visual BA!
    X2, obs_cam2, obs_pt2, obs_xn2, obs_yn2 = triangulate_all(c, R_C, max_px_init=5.0)
    if len(X2) > 1200:
        counts = np.bincount(obs_pt2, minlength=len(X2))
        keep_ids = np.argsort(-counts)[:1200]
        keep_set = np.zeros(len(X2), dtype=bool); keep_set[keep_ids] = True
        remap = np.full(len(X2), -1, dtype=np.int32); remap[keep_ids] = np.arange(len(keep_ids))
        m = keep_set[obs_pt2]
        X2 = X2[keep_ids]; obs_cam2 = obs_cam2[m]; obs_pt2 = remap[obs_pt2[m]]; obs_xn2 = obs_xn2[m]; obs_yn2 = obs_yn2[m]

    c, R_C, X2, med2 = run_schur_ba(c, R_C, X2, obs_cam2, obs_pt2, obs_xn2, obs_yn2, dof=6, n_iter=20, cauchy_px=1.5)

    a0 = a - win_start
    return c[a0:a0 + L], R_C[a0:a0 + L], len(X2), len(obs_cam2), med2


def main():
    t_all = pq.read_table(ra.PARQUET)
    gAw_all = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
    gBw_all = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
    ps_all = np.stack(t_all["pose_source"].to_numpy())

    tgc_samp = json.load(open(OUT_DIR / "tgc_sampson.json"))
    # Use ep1 non-holdout calibrated rig extrinsics (verified consistent to 8 mm / 0.47 deg across episodes)
    Tgc_rig = {
        "A": (np.array(tgc_samp["ep1_A"]["R_gc"]), np.array(tgc_samp["ep1_A"]["t_gc_mm"]) / 1000.0),
        "B": (np.array(tgc_samp["ep1_B"]["R_gc"]), np.array(tgc_samp["ep1_B"]["t_gc_mm"]) / 1000.0),
    }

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
            print(f"\n--- {ep} Gripper {grip} (t_gc={np.round(t_gc*1000,1)} mm) ---")

            # Gyro (fit on non-holdout ONLY)
            imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[grip]}.parquet")
            t_imu = imu["t_rel_s"].to_numpy()
            gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
            R_G_est, td, R_gi, bias, g_med = ra.fit_gyro_and_bridge(R_G, t_imu, gyro, t_frames, non_hold, cfg["hold"])
            # Also compute step camera-frame gyro rotations dR_cam_gyro[k]
            dR_i = ra.integrate_gyro_steps(t_imu, gyro, t_frames + td * 1e-3, bias=bias)
            dR_g_gyro = np.einsum("ij,njk,lk->nil", R_gi, dR_i, R_gi)
            dR_cam_gyro = np.einsum("ji,njk,kl->nil", R_gc, dR_g_gyro, R_gc)

            R_C_prior = np.einsum("nij,jk->nik", R_G_est, R_gc)
            c_known = p_G + np.einsum("nij,j->ni", R_G, t_gc)

            frames = ra.load_video_gray(grip, off, n)

            win_recs = []
            all_errs = []
            all_rot_errs = []
            for (a, b_end) in cfg["hold"]:
                t0 = time.time()
                win_start = max(0, a - 120)
                win_end = min(n, b_end + 120)
                tracks, n_klt, n_sift = build_local_tracks(frames, win_start, win_end, K, D, ra.MASK_X[grip], R_C_prior)
                c_opt, R_C_opt, n_pts, n_obs, med_px = solve_local_ba_window(
                    tracks, a, b_end, win_start, win_end, non_hold, c_known, R_C_prior, dR_cam_gyro, K[0, 0], K[1, 1]
                )
                # Convert camera pose back to gripper pose!
                R_G_opt = np.einsum("nij,kj->nik", R_C_opt, R_gc)
                p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, t_gc)

                err_mm = np.linalg.norm(p_G_opt - p_G[a:b_end], axis=1) * 1000.0
                dR = R_G_opt.swapaxes(1, 2) @ R_G[a:b_end]
                rot_err = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
                all_errs.append(err_mm)
                all_rot_errs.append(rot_err)
                dt_s = time.time() - t0
                rec = {
                    "win": [a, b_end], "dt_s": round(dt_s, 1),
                    "n_klt": n_klt, "n_sift": n_sift, "n_pts": n_pts, "n_obs": n_obs, "reproj_med_px": round(med_px, 2),
                    "mean_mm": float(np.mean(err_mm)), "rms_mm": float(np.sqrt(np.mean(err_mm**2))),
                    "med_mm": float(np.median(err_mm)), "p90_mm": float(np.percentile(err_mm, 90)),
                    "max_mm": float(np.max(err_mm)), "rot_med_deg": float(np.median(rot_err)),
                }
                win_recs.append(rec)
                print(f"  win [{a:4d},{b_end:4d}) ({dt_s:4.1f}s, {n_pts:4d}pts, {n_obs:5d}obs, reproj={med_px:.2f}px): "
                      f"mean={rec['mean_mm']:5.1f} rms={rec['rms_mm']:5.1f} med={rec['med_mm']:5.1f} "
                      f"p90={rec['p90_mm']:5.1f} max={rec['max_mm']:5.1f} mm | rot_med={rec['rot_med_deg']:.2f} deg")

            cat = np.concatenate(all_errs)
            cat_r = np.concatenate(all_rot_errs)
            arm_rec = {
                "holdout_mean_mm": float(np.mean(cat)),
                "holdout_rms_mm": float(np.sqrt(np.mean(cat**2))),
                "holdout_med_mm": float(np.median(cat)),
                "holdout_p90_mm": float(np.percentile(cat, 90)),
                "holdout_max_mm": float(np.max(cat)),
                "holdout_rot_med_deg": float(np.median(cat_r)),
                "windows": win_recs,
            }
            results[f"{ep}_{grip}"] = arm_rec
            print(f"  >>> {ep} {grip} ROUTE-C HOLDOUT: mean={arm_rec['holdout_mean_mm']:.1f} mm | "
                  f"RMS={arm_rec['holdout_rms_mm']:.1f} mm | med={arm_rec['holdout_med_mm']:.1f} mm | "
                  f"p90={arm_rec['holdout_p90_mm']:.1f} mm | rot={arm_rec['holdout_rot_med_deg']:.2f} deg")

    json.dump(results, open(OUT_DIR / "route_c_local_ba_results.json", "w"), indent=2)
    print(f"\nSaved to {OUT_DIR / 'route_c_local_ba_results.json'}")


if __name__ == "__main__":
    main()
