#!/usr/bin/env python3
"""Route C-v2: Local-Window Gyro-Visual Bundle Adjustment (Exact Vectorized Schur Complement)
with ALL 5 surgical upgrades over Route C-v1:
  1. Dynamic ArUco cube masking (DICT_4X4_50, 2.2x expanded bbox) removes the OTHER gripper's moving cube.
  2. Gyro-voter track filter removes camera-rigid held objects (box held in gripper jaws) before triangulation.
  3. Bidirectional Incremental Known-Rotation VO+PnP initialization (forward from a-1 AND backward from b)
     eliminates the straight-line bridge failure when the gripper swings away from anchor views.
  4. Per-frame balanced track selection (prevents anchor-heavy ends from starving middle holdout frames).
  5. 3-stage progressive Schur-complement BA (3-DoF -> 3-DoF -> 6-DoF with gyro factors & z >= 0.22 m guard).

100% Zero-Leakage Protocol:
  - T_gc and gyro (td, R_gi, bias) calibrated strictly on non-holdout frames (~hold & ps==1).
  - Anchors strictly in local window [a-120, a) U [b, b+120) with (~hold & ps==1).
  - Holdout frames [a, b) use ONLY their own masked wrist images + 300 Hz gyro.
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


def build_frame_masks(frames, win_start, win_end, mask_x):
    """Static geometric mask (x < mask_x) minus dynamically detected ArUco cubes (other gripper!)."""
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    masks = {}
    n_aruco_fr = 0
    for fi in range(win_start, win_end):
        m = np.zeros((400, 640), dtype=np.uint8)
        m[:, :mask_x] = 255
        m[:8, :] = 0; m[-8:, :] = 0; m[:, :8] = 0
        corners, ids, _ = det.detectMarkers(frames[fi])
        hit = False
        if corners is not None and len(corners) > 0:
            for c in corners:
                pts = c[0]  # (4, 2)
                cx, cy = pts.mean(axis=0)
                if cx < mask_x + 40:
                    hit = True
                    # Expand box around marker by 2.2x to cover whole cube + mount + fingers
                    hw = max(30.0, (pts[:, 0].max() - pts[:, 0].min()) * 1.4)
                    hh = max(30.0, (pts[:, 1].max() - pts[:, 1].min()) * 1.4)
                    x0 = max(0, int(cx - hw)); x1 = min(640, int(cx + hw))
                    y0 = max(0, int(cy - hh)); y1 = min(400, int(cy + hh))
                    m[y0:y1, x0:x1] = 0
        if hit:
            n_aruco_fr += 1
        masks[fi] = m
    return masks, n_aruco_fr


def is_gyro_voter_track(tr_px, rays, R_C_prior, K, D):
    """Detect camera-rigid held objects (zero-motion voters):
    If gyro rotation predicts > 6 px pixel flow over the track span (or sub-spans),
    but observed pixel displacement is < 0.25 * rotational flow (or < 3 px), REJECT."""
    m = len(tr_px)
    if m < 3:
        return False
    # Check full span and midpoint spans
    checks = [(0, m - 1)]
    if m >= 6:
        checks.extend([(0, m // 2), (m // 2, m - 1)])
    for i0, i1 in checks:
        f0, u0, v0 = tr_px[i0]
        f1, u1, v1 = tr_px[i1]
        d_obs = np.hypot(u1 - u0, v1 - v0)
        # Predict where ray_0 would land in frame f1 under pure camera rotation R_C[f1]^T R_C[f0]
        ray_rot = (R_C_prior[f1].T @ R_C_prior[f0]) @ rays[i0]
        if ray_rot[2] <= 0.15:
            continue
        uv_rot = ra.project_kb(ray_rot[None, :], K, D)[0]
        d_rot = np.hypot(uv_rot[0] - u0, uv_rot[1] - v0)
        if d_rot > 6.0 and (d_obs < 0.25 * d_rot or d_obs < 3.0):
            return True
    return False


def build_local_tracks_v2(frames, win_start, win_end, K, D, mask_x, R_C_prior):
    """Build ArUco-masked, gyro-voter-filtered 30 fps KLT tracks + SIFT revisit tracks."""
    masks, n_aruco_fr = build_frame_masks(frames, win_start, win_end, mask_x)

    # --- 1. Continuous 30 fps Forward-Backward KLT tracks ---
    klt_params = dict(winSize=(21, 21), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    active = {}
    finished = []
    next_tid = 0

    def detect_new(img, base_mask, cur_pts, max_n=320):
        m = base_mask.copy()
        for pt in cur_pts:
            cv2.circle(m, (int(round(pt[0])), int(round(pt[1]))), 9, 0, -1)
        need = max_n - len(cur_pts)
        if need <= 10:
            return []
        corners = cv2.goodFeaturesToTrack(img, maxCorners=need, qualityLevel=0.008,
                                          minDistance=9, mask=m, blockSize=5)
        if corners is None:
            return []
        return corners.reshape(-1, 2)

    for fi in range(win_start, win_end):
        im = frames[fi]
        fm = masks[fi]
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
                iu, iv = int(round(u)), int(round(v))
                if s1 == 1 and s2 == 1 and e_fb < 0.7 and 4 <= iu < mask_x - 2 and 4 <= iv < 396 and fm[iv, iu] > 0:
                    active[tid].append((fi, u, v))
                    new_active[tid] = active[tid]
                else:
                    if len(active[tid]) >= 4:
                        finished.append(active[tid])
            active = new_active

        if (fi - win_start) % 3 == 0 or len(active) < 160:
            cur_pts = [active[t][-1][1:] for t in active]
            new_c = detect_new(im, fm, cur_pts, max_n=320)
            for u, v in new_c:
                active[next_tid] = [(fi, float(u), float(v))]
                next_tid += 1

    for tr in active.values():
        if len(tr) >= 4:
            finished.append(tr)

    tracks = []
    n_voters_dropped = 0
    for tr in finished:
        # Keep stride-1 for short tracks (<= 10 frames) so fast motion middle has dense frame-to-frame links!
        if len(tr) > 15:
            sub = tr[::2]
            if sub[-1][0] != tr[-1][0]:
                sub.append(tr[-1])
        else:
            sub = tr
        pts = np.array([[u, v] for _, u, v in sub], dtype=np.float64)
        rays = ra.undistort_kb_rays(pts, K, D)
        ok = rays[:, 2] > 0.25
        if ok.sum() < 4:
            continue
        sub_ok = [sub[i] for i in range(len(sub)) if ok[i]]
        rays_ok = rays[ok]
        if is_gyro_voter_track(sub_ok, rays_ok, R_C_prior, K, D):
            n_voters_dropped += 1
            continue
        obs = [(sub_ok[i][0], rays_ok[i, 0] / rays_ok[i, 2], rays_ok[i, 1] / rays_ok[i, 2], rays_ok[i])
               for i in range(len(sub_ok))]
        tracks.append(obs)
    n_klt = len(tracks)

    # --- 2. SIFT revisit tracks across keyframes (every 5th frame) ---
    sift = cv2.SIFT_create(nfeatures=900)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    kf_idx = list(range(win_start, win_end, 5))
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
        angs = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
        cands = set()
        for s in (1, 2, 4, 8):
            if i + s < nk:
                cands.add(i + s)
        rev = [j for j in range(i + 10, nk) if angs[j] < 45.0]
        if len(rev) > 12:
            rev = [rev[k] for k in np.linspace(0, len(rev) - 1, 12).astype(int)]
        cands.update(rev)
        f1 = kfv[i]
        _, r1, d1 = feats[f1]
        for j in sorted(cands):
            f2 = kfv[j]
            _, r2, d2 = feats[f2]
            ms = bf.knnMatch(d1, d2, k=2)
            good = [m for m, nn in ms if m.distance < 0.72 * nn.distance and r1[m.queryIdx, 2] > 0.25 and r2[m.trainIdx, 2] > 0.25]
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
    for nodes in sift_groups.values():
        by_f = {}
        for fi, ki in nodes:
            if fi not in by_f:
                by_f[fi] = ki
        if len(by_f) < 3:
            continue
        items = sorted(by_f.items())
        tr_px = [(fi, float(feats[fi][0][ki][0]), float(feats[fi][0][ki][1])) for fi, ki in items]
        rays_ok = np.array([feats[fi][1][ki] for fi, ki in items])
        if is_gyro_voter_track(tr_px, rays_ok, R_C_prior, K, D):
            n_voters_dropped += 1
            continue
        obs = [(fi, rays_ok[idx, 0] / rays_ok[idx, 2], rays_ok[idx, 1] / rays_ok[idx, 2], rays_ok[idx])
               for idx, (fi, _) in enumerate(items)]
        tracks.append(obs)

    return tracks, n_klt, len(tracks) - n_klt, n_aruco_fr, n_voters_dropped


def triangulate_track_vec(centers, dirs):
    I = np.eye(3)
    P = I[None, :, :] - dirs[:, :, None] * dirs[:, None, :]
    A = P.sum(axis=0)
    if np.linalg.cond(A) > 1e5:
        return None
    b = np.einsum("nij,nj->i", P, centers)
    return np.linalg.solve(A, b)


def ransac_2pt_center(xn_arr, yn_arr, rays_arr, X_arr, Rc, fx, fy, thresh_px=5.0, max_iter=150, rng=None):
    """Known-rotation 2-point RANSAC for camera center c, followed by Huber-IRLS refinement."""
    m = len(X_arr)
    if m < 4:
        return None, 0
    if rng is None:
        rng = np.random.default_rng(0)
    dirs_w = (Rc @ rays_arr.T).T
    I = np.eye(3)
    Ps = I[None, :, :] - dirs_w[:, :, None] * dirs_w[:, None, :]
    bs = np.einsum("nij,nj->ni", Ps, X_arr)
    best_cnt, best_c, best_inl = 0, None, None
    n_try = min(max_iter, m * (m - 1) // 2)
    for _ in range(n_try):
        p_i, p_j = rng.choice(m, size=2, replace=False)
        A = Ps[p_i] + Ps[p_j]
        if np.linalg.cond(A) > 1e5:
            continue
        cc = np.linalg.solve(A, bs[p_i] + bs[p_j])
        Xc = (X_arr - cc[None, :]) @ Rc
        vz = Xc[:, 2] > 0.15
        if vz.sum() <= best_cnt:
            continue
        err = np.full(m, 1e6)
        err[vz] = np.hypot(fx * (Xc[vz, 0] / Xc[vz, 2] - xn_arr[vz]),
                           fy * (Xc[vz, 1] / Xc[vz, 2] - yn_arr[vz]))
        inl = vz & (err < thresh_px)
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt; best_c = cc; best_inl = inl
    if best_c is None or best_cnt < 4:
        return None, best_cnt
    # Quick weighted linear ray-intersection refinement on inliers
    A_ref = Ps[best_inl].sum(axis=0)
    b_ref = bs[best_inl].sum(axis=0)
    if np.linalg.cond(A_ref) < 1e5:
        c_ref = np.linalg.solve(A_ref, b_ref)
        # Keep refined if it doesn't worsen inlier count
        Xc = (X_arr - c_ref[None, :]) @ Rc
        vz = Xc[:, 2] > 0.15
        err = np.full(m, 1e6)
        err[vz] = np.hypot(fx * (Xc[vz, 0] / Xc[vz, 2] - xn_arr[vz]),
                           fy * (Xc[vz, 1] / Xc[vz, 2] - yn_arr[vz]))
        if int((vz & (err < thresh_px)).sum()) >= best_cnt - 1:
            best_c = c_ref
    return best_c, best_cnt


def bidirectional_incremental_init(tracks, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior, fx, fy):
    """Initialize holdout camera centers by marching FORWARD from pre-anchors and BACKWARD from post-anchors,
    triangulating new tracks online as frames are localized — NEVER collapsing to a straight line!"""
    L = b_end - a
    # Pre-index tracks by frame
    tr_by_frame = {fi: [] for fi in range(win_start, win_end)}
    for tid, tr in enumerate(tracks):
        for o in tr:
            if win_start <= o[0] < win_end:
                tr_by_frame[o[0]].append((tid, o))

    # Triangulate anchor-only points once
    anc_X = {}
    for tid, tr in enumerate(tracks):
        ao = [o for o in tr if is_anchor[o[0]]]
        if len(ao) < 2:
            continue
        cs = np.array([c_known[o[0]] for o in ao])
        ds = np.array([R_C_prior[o[0]] @ o[3] for o in ao])
        if np.degrees(np.arccos(np.clip((ds @ ds.T).min(), -1, 1))) < 2.5:
            continue
        X = triangulate_track_vec(cs, ds)
        if X is None:
            continue
        ok_n = 0
        for o in ao:
            Xc = R_C_prior[o[0]].T @ (X - c_known[o[0]])
            if 0.20 < Xc[2] < 8.0 and np.hypot(fx*(Xc[0]/Xc[2]-o[1]), fy*(Xc[1]/Xc[2]-o[2])) < 3.0:
                ok_n += 1
        if ok_n >= 2:
            anc_X[tid] = X

    def march(direction):
        c_est = c_known.copy()
        localized = is_anchor.copy()
        map_X = dict(anc_X)
        rng = np.random.default_rng(42 if direction == 1 else 99)
        order = range(a, b_end) if direction == 1 else range(b_end - 1, a - 1, -1)
        obs_ok = np.zeros(L, dtype=bool)

        for fi in order:
            prev_fi = fi - direction
            # Gather visible 3D points in map_X
            xns, yns, rays_l, Xs = [], [], [], []
            for tid, o in tr_by_frame[fi]:
                if tid in map_X:
                    xns.append(o[1]); yns.append(o[2]); rays_l.append(o[3]); Xs.append(map_X[tid])
            cc, cnt = None, 0
            if len(Xs) >= 4:
                cc, cnt = ransac_2pt_center(
                    np.array(xns), np.array(yns), np.array(rays_l), np.array(Xs),
                    R_C_prior[fi], fx, fy, thresh_px=6.0, max_iter=120, rng=rng
                )
            # Sanity jump guard: max 0.12 m/frame (3.6 m/s) from previous localized frame
            if cc is not None and cnt >= 5 and np.linalg.norm(cc - c_est[prev_fi]) < 0.15:
                c_est[fi] = cc
                localized[fi] = True
                obs_ok[fi - a] = True
            else:
                # Extrapolate with damped velocity from last 2 frames
                prev2 = prev_fi - direction
                if localized[prev_fi] and win_start <= prev2 < win_end and localized[prev2]:
                    c_est[fi] = c_est[prev_fi] + 0.5 * (c_est[prev_fi] - c_est[prev2])
                else:
                    c_est[fi] = c_est[prev_fi]
                # Do NOT mark localized=True so we don't triangulate garbage from extrapolated poses

            # Triangulate newly mature tracks using localized frames so far!
            if localized[fi]:
                for tid, _ in tr_by_frame[fi]:
                    if tid in map_X:
                        continue
                    tr = tracks[tid]
                    lo = [o for o in tr if win_start <= o[0] < win_end and localized[o[0]]]
                    if len(lo) < 3:
                        continue
                    cs = np.array([c_est[o[0]] for o in lo])
                    ds = np.array([R_C_prior[o[0]] @ o[3] for o in lo])
                    if np.degrees(np.arccos(np.clip((ds @ ds.T).min(), -1, 1))) < 2.5:
                        continue
                    X = triangulate_track_vec(cs, ds)
                    if X is None or not np.all(np.isfinite(X)):
                        continue
                    ok_n = 0
                    for o in lo:
                        Xc = R_C_prior[o[0]].T @ (X - c_est[o[0]])
                        if 0.22 < Xc[2] < 8.0 and np.hypot(fx*(Xc[0]/Xc[2]-o[1]), fy*(Xc[1]/Xc[2]-o[2])) < 3.5:
                            ok_n += 1
                    if ok_n >= 3:
                        map_X[tid] = X
        return c_est[a:b_end], obs_ok

    c_fwd, ok_fwd = march(+1)
    c_bwd, ok_bwd = march(-1)

    # Smoothly blend forward & backward marches (weighted by proximity to their anchored start!)
    c_blend = np.zeros((L, 3))
    w_blend = np.zeros(L)
    for i in range(L):
        t_frac = (i + 1) / float(L + 1)
        wf = (1.0 - t_frac) if ok_fwd[i] else 0.0
        wb = t_frac if ok_bwd[i] else 0.0
        if wf + wb > 0:
            c_blend[i] = (wf * c_fwd[i] + wb * c_bwd[i]) / (wf + wb)
            w_blend[i] = 2.0
    if (w_blend > 0).any():
        return ra.smooth_window_positions(c_blend, w_blend, c_known[a - 1], c_known[b_end], lam_vel=0.2, lam_acc=10.0)
    # Fallback linear bridge
    return np.linspace(c_known[a - 1], c_known[b_end], L + 2)[1:-1]


def solve_local_ba_window_v2(tracks, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior, dR_cam_gyro, fx, fy):
    L = b_end - a
    n_win = win_end - win_start
    R_C = R_C_prior[win_start:win_end].copy()
    c = c_known[win_start:win_end].copy()

    # Bidirectional incremental VO+PnP initialization!
    c_init = bidirectional_incremental_init(tracks, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior, fx, fy)
    c[a - win_start:b_end - win_start] = c_init

    free_idx = np.full(n_win, -1, dtype=np.int32)
    for i in range(L):
        free_idx[a - win_start + i] = i

    def triangulate_balanced(c_cur, R_cur, max_px_init=10.0, min_z=0.22, max_pts=1500):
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
            X = triangulate_track_vec(cs, ds)
            if X is None or not np.all(np.isfinite(X)):
                continue
            good_o = []
            for li, o in zip(lidx, valid_o):
                Xc = R_cur[li].T @ (X - c_cur[li])
                if Xc[2] < min_z or Xc[2] > 7.0:
                    continue
                ex = fx * (Xc[0] / Xc[2] - o[1])
                ey = fy * (Xc[1] / Xc[2] - o[2])
                if np.hypot(ex, ey) < max_px_init:
                    good_o.append((li, o[1], o[2]))
            if len(good_o) < 3:
                continue
            fset = [free_idx[li] for li, _, _ in good_o if free_idx[li] >= 0]
            if not fset:
                continue
            cand_X.append(X)
            cand_obs.append(good_o)
            cand_fset.append(fset)

        n_cand = len(cand_X)
        if n_cand == 0:
            return np.zeros((0, 3)), np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0), np.zeros(0)

        # Balanced selection: first guarantee coverage for frames with fewest tracks, then fill by length!
        if n_cand <= max_pts:
            chosen = list(range(n_cand))
        else:
            chosen_set = set()
            frame_cov = np.zeros(L, dtype=int)
            # Sort candidates by length descending
            by_len = np.argsort([-len(o) for o in cand_obs])
            # Pass 1: give every holdout frame at least 35 tracks (prioritizing rarest frames)
            by_frame = [[] for _ in range(L)]
            for idx in by_len:
                for fi_f in cand_fset[idx]:
                    by_frame[fi_f].append(idx)
            # Sort frames by available tracks ascending
            f_order = np.argsort([len(lst) for lst in by_frame])
            for fi_f in f_order:
                for idx in by_frame[fi_f]:
                    if frame_cov[fi_f] >= 35 or len(chosen_set) >= max_pts:
                        break
                    if idx not in chosen_set:
                        chosen_set.add(idx)
                        for ff in cand_fset[idx]:
                            frame_cov[ff] += 1
            # Pass 2: fill remaining budget with longest tracks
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

    def add_smooth_prior(H_cc, g_c, c_cur, dof, w_vel=15.0, w_acc=100.0):
        a0 = a - win_start
        wv2 = w_vel * w_vel
        for t in range(-1, L):
            r = c_cur[a0 + t + 1] - c_cur[a0 + t]
            if 0 <= t < L:
                si = t * dof
                for k in range(3):
                    H_cc[si + k, si + k] += wv2; g_c[si + k] -= wv2 * r[k]
            if 0 <= t + 1 < L:
                sj = (t + 1) * dof
                for k in range(3):
                    H_cc[sj + k, sj + k] += wv2; g_c[sj + k] += wv2 * r[k]
            if 0 <= t < L and 0 <= t + 1 < L:
                si, sj = t * dof, (t + 1) * dof
                for k in range(3):
                    H_cc[si + k, sj + k] -= wv2; H_cc[sj + k, si + k] -= wv2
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
        w2 = (1.0 / np.radians(sigma_deg)) ** 2
        a0 = a - win_start
        for step in range(-1, L):
            li0, li1 = a0 + step, a0 + step + 1
            dR_g = dR_cam_gyro[win_start + li0]
            r = Rot.from_matrix((R_cur[li0] @ dR_g).T @ R_cur[li1]).as_rotvec()
            J0 = -dR_g.T
            if 0 <= step < L:
                s0 = step * 6 + 3
                H_cc[s0:s0+3, s0:s0+3] += w2 * (J0.T @ J0)
                g_c[s0:s0+3] += w2 * (J0.T @ r)
            if 0 <= step + 1 < L:
                s1 = (step + 1) * 6 + 3
                H_cc[s1:s1+3, s1:s1+3] += w2 * np.eye(3)
                g_c[s1:s1+3] += w2 * r
            if 0 <= step < L and 0 <= step + 1 < L:
                s0, s1 = step * 6 + 3, (step + 1) * 6 + 3
                H_cc[s0:s0+3, s1:s1+3] += w2 * J0.T
                H_cc[s1:s1+3, s0:s0+3] += w2 * J0

    def run_schur_ba(c_cur, R_cur, X, obs_cam, obs_pt, obs_xn, obs_yn, dof=3, n_iter=15, cauchy_px=2.0):
        n_pts = len(X)
        if n_pts < 10:
            return c_cur, R_cur, X, np.inf
        cam_fidx = free_idx[obs_cam]
        is_free_obs = cam_fidx >= 0
        lam = 1e-2

        for _ in range(n_iter):
            Rc_obs = R_cur[obs_cam]
            cc_obs = c_cur[obs_cam]
            Xc = np.einsum("nji,nj->ni", Rc_obs, X[obs_pt] - cc_obs)
            z = np.maximum(Xc[:, 2], 0.05)
            inv_z = 1.0 / z
            inv_z2 = inv_z * inv_z
            ex = fx * (Xc[:, 0] * inv_z - obs_xn)
            ey = fy * (Xc[:, 1] * inv_z - obs_yn)
            e = np.stack([ex, ey], axis=1)
            w = 1.0 / (1.0 + (ex * ex + ey * ey) / (cauchy_px * cauchy_px))
            w = np.where(Xc[:, 2] > 0.15, w, 0.0)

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
                J_rot = np.einsum("mij,mjk->mik", Jp_f, skew)
                f_Jcam = np.concatenate([J_c[f_mask], J_rot], axis=2)

            wf_Jcam = f_w[:, None, None] * f_Jcam
            H_cc_diag = np.zeros((L, dof, dof), dtype=np.float64)
            g_c_arr = np.zeros((L, dof), dtype=np.float64)
            np.add.at(H_cc_diag, f_cam, np.einsum("mij,mik->mjk", wf_Jcam, f_Jcam))
            np.add.at(g_c_arr, f_cam, np.einsum("mij,mi->mj", wf_Jcam, f_e))

            H_cp_obs = np.einsum("mij,mik->mjk", wf_Jcam, f_JX)
            H_cp_mat = np.zeros((L * dof, n_pts * 3), dtype=np.float64)
            row_base = f_cam * dof; col_base = f_pt * 3
            for r_off in range(dof):
                for c_off in range(3):
                    np.add.at(H_cp_mat, (row_base + r_off, col_base + c_off), H_cp_obs[:, r_off, c_off])

            H_cp_3d = H_cp_mat.reshape(L * dof, n_pts, 3)
            Y_3d = np.einsum("kni,nij->knj", H_cp_3d, H_pp_inv)
            S_mat = Y_3d.reshape(L * dof, n_pts * 3) @ H_cp_mat.T
            rhs_schur = np.einsum("kni,ni->k", Y_3d, g_p)

            H_cc = np.zeros((L * dof, L * dof), dtype=np.float64)
            for ci in range(L):
                H_cc[ci*dof:(ci+1)*dof, ci*dof:(ci+1)*dof] = H_cc_diag[ci]
            g_c = g_c_arr.ravel()

            add_smooth_prior(H_cc, g_c, c_cur, dof, w_vel=15.0, w_acc=110.0)
            if dof == 6:
                add_gyro_prior(H_cc, g_c, R_cur, sigma_deg=0.15)

            A_red = H_cc - S_mat
            A_red[np.diag_indices_from(A_red)] += lam + 1e-3
            try:
                dx_c = np.linalg.solve(A_red, -(g_c - rhs_schur))
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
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
            X = X + np.clip(dx_p, -0.2, 0.2)
            if np.max(np.abs(dx_c_2d[:, :3])) < 1e-4:
                break
            lam = max(lam * 0.7, 1e-4)

        Xc = np.einsum("nji,nj->ni", R_cur[obs_cam], X[obs_pt] - c_cur[obs_cam])
        z = np.maximum(Xc[:, 2], 0.05)
        err_px = np.hypot(fx * (Xc[:, 0] / z - obs_xn), fy * (Xc[:, 1] / z - obs_yn))
        return c_cur, R_cur, X, float(np.median(err_px))

    # Stage 1: 3-DoF coarse
    X, oc, op, ox, oy = triangulate_balanced(c, R_C, max_px_init=12.0, min_z=0.22, max_pts=1500)
    c, R_C, X, _ = run_schur_ba(c, R_C, X, oc, op, ox, oy, dof=3, n_iter=15, cauchy_px=3.0)
    # Stage 2: 3-DoF re-triangulated (pulls in middle-of-window tracks!)
    X, oc, op, ox, oy = triangulate_balanced(c, R_C, max_px_init=6.0, min_z=0.22, max_pts=1500)
    c, R_C, X, _ = run_schur_ba(c, R_C, X, oc, op, ox, oy, dof=3, n_iter=15, cauchy_px=1.8)
    # Stage 3: 6-DoF Gyro-Visual BA
    X, oc, op, ox, oy = triangulate_balanced(c, R_C, max_px_init=4.0, min_z=0.22, max_pts=1500)
    c, R_C, X, med_px = run_schur_ba(c, R_C, X, oc, op, ox, oy, dof=6, n_iter=20, cauchy_px=1.3)

    a0 = a - win_start
    return c[a0:a0 + L], R_C[a0:a0 + L], len(X), len(oc), med_px, c_init


def main():
    t_all = pq.read_table(ra.PARQUET)
    gAw_all = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
    gBw_all = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
    ps_all = np.stack(t_all["pose_source"].to_numpy())

    tgc_samp = json.load(open(OUT_DIR / "tgc_sampson.json"))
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

            imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[grip]}.parquet")
            t_imu = imu["t_rel_s"].to_numpy()
            gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
            R_G_est, td, R_gi, bias, _ = ra.fit_gyro_and_bridge(R_G, t_imu, gyro, t_frames, non_hold, cfg["hold"])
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
                tracks, n_klt, n_sift, n_aruco, n_vot = build_local_tracks_v2(
                    frames, win_start, win_end, K, D, ra.MASK_X[grip], R_C_prior
                )
                c_opt, R_C_opt, n_pts, n_obs, med_px, c_init = solve_local_ba_window_v2(
                    tracks, a, b_end, win_start, win_end, non_hold, c_known, R_C_prior, dR_cam_gyro, K[0, 0], K[1, 1]
                )
                R_G_opt = np.einsum("nij,kj->nik", R_C_opt, R_gc)
                p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, t_gc)
                p_G_init = c_init - np.einsum("nij,j->ni", R_G_est[a:b_end], t_gc)

                err_init = np.linalg.norm(p_G_init - p_G[a:b_end], axis=1) * 1000.0
                err_mm = np.linalg.norm(p_G_opt - p_G[a:b_end], axis=1) * 1000.0
                dR = R_G_opt.swapaxes(1, 2) @ R_G[a:b_end]
                rot_err = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
                all_errs.append(err_mm)
                all_rot_errs.append(rot_err)
                dt_s = time.time() - t0
                rec = {
                    "win": [a, b_end], "dt_s": round(dt_s, 1),
                    "n_aruco_fr": n_aruco, "n_voters_dropped": n_vot,
                    "n_pts": n_pts, "n_obs": n_obs, "reproj_med_px": round(med_px, 2),
                    "init_mean_mm": float(np.mean(err_init)),
                    "mean_mm": float(np.mean(err_mm)), "rms_mm": float(np.sqrt(np.mean(err_mm**2))),
                    "med_mm": float(np.median(err_mm)), "p90_mm": float(np.percentile(err_mm, 90)),
                    "max_mm": float(np.max(err_mm)), "rot_med_deg": float(np.median(rot_err)),
                }
                win_recs.append(rec)
                print(f"  win [{a:4d},{b_end:4d}) ({dt_s:4.1f}s, aruco={n_aruco:3d}fr, vot={n_vot:3d}, {n_pts:4d}pts, {med_px:.2f}px): "
                      f"init={rec['init_mean_mm']:5.1f} -> mean={rec['mean_mm']:5.1f} rms={rec['rms_mm']:5.1f} "
                      f"med={rec['med_mm']:5.1f} p90={rec['p90_mm']:5.1f} max={rec['max_mm']:5.1f} mm | rot={rec['rot_med_deg']:.2f} deg")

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
            print(f"  >>> {ep} {grip} ROUTE-C-v2 HOLDOUT: mean={arm_rec['holdout_mean_mm']:.1f} mm | "
                  f"RMS={arm_rec['holdout_rms_mm']:.1f} mm | med={arm_rec['holdout_med_mm']:.1f} mm | "
                  f"p90={arm_rec['holdout_p90_mm']:.1f} mm | rot={arm_rec['holdout_rot_med_deg']:.2f} deg")

    # Overall 4-arm summary
    means = [results[k]["holdout_mean_mm"] for k in ["ep1_A", "ep1_B", "ep2_A", "ep2_B"]]
    meds = [results[k]["holdout_med_mm"] for k in ["ep1_A", "ep1_B", "ep2_A", "ep2_B"]]
    print(f"\n================ ROUTE-C-v2 OVERALL ================")
    print(f"  4-arm mean-of-means: {np.mean(means):.1f} mm  ({[round(x, 1) for x in means]})")
    print(f"  4-arm mean-of-meds:  {np.mean(meds):.1f} mm  ({[round(x, 1) for x in meds]})")
    json.dump(results, open(OUT_DIR / "route_c_v2_results.json", "w"), indent=2)
    print(f"Saved to {OUT_DIR / 'route_c_v2_results.json'}")


if __name__ == "__main__":
    main()
