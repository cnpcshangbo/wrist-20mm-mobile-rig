#!/usr/bin/env python3
"""Route A: Pixel-reprojection Hand-Eye T_gc Calibration + Non-Holdout Static 3D Wrist Map
+ Known-Rotation (Gyro) 2-pt RANSAC & 6-DoF PnP + Coupled Smoother on mobile_umi_test_3.

Zero holdout leakage:
- Calibration of T_gc, R_gi, gyro bias, td, and 3D map {X_j} uses ONLY non-holdout frames (~hold & ps==1).
- Holdout frames [a, b) use ONLY their own masked wrist image + 300 Hz wrist gyro + boundary poses (a-1, b).
"""
import json, os, time
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

# ---------------------------------------------------------------------------
# Paths. Every machine-specific location is resolved here, once, from
# environment variables with defaults that point at this lab server:
#   WRIST_OUT_DIR      where result JSONs (and tgc_sampson.json) are read/written
#                      (default: the directory containing this file)
#   WRIST_DATA_ROOT    root of the mobile_umi_test_3 dataset
#                      (contains data/chunk-000/file-000.parquet and videos/)
#   WRIST_SAMPLES_DIR  root of the starpilot-mobile-umi-samples checkout
#                      (contains mumi_mobile_umi_test_3_ep1/ and _ep2/)
#   WRIST_VGGT_ROOT    VGGT checkout (contains source/ and weights/model.safetensors)
# All other scripts in this package import these constants from this module.
# ---------------------------------------------------------------------------
_PKG_DIR = Path(__file__).resolve().parent


def _env_path(name, default):
    return Path(os.environ.get(name, default))


OUT_DIR = _env_path("WRIST_OUT_DIR", str(_PKG_DIR))
DATA_ROOT = _env_path(
    "WRIST_DATA_ROOT",
    "/mnt/mtrail-nas/starpilot-data/validation-full-corpus/data/mobile_umi_test_3",
)
SAMPLES = _env_path(
    "WRIST_SAMPLES_DIR",
    "/home/leichengadmin/starpilot-qc/public-extra/starpilot-mobile-umi-samples",
)
VGGT_ROOT = _env_path(
    "WRIST_VGGT_ROOT", "/home/leichengadmin/vggt-litter-trial-20260930"
)
PARQUET = str(DATA_ROOT / "data/chunk-000/file-000.parquet")
VID_DIR = str(DATA_ROOT / "videos")

EP_CFG = {
    "ep1": {
        "off": 1200, "n": 2306,
        "hold": [(300, 450), (900, 1050), (1500, 1650), (2100, 2250)],
        "dir": f"{SAMPLES}/mumi_mobile_umi_test_3_ep1",
    },
    "ep2": {
        "off": 3506, "n": 593,
        "hold": [(100, 250), (350, 500)],
        "dir": f"{SAMPLES}/mumi_mobile_umi_test_3_ep2",
    },
}

# Geometric voter mask (x >= mask_x is masked out: gripper body + cube)
MASK_X = {"A": 380, "B": 470}
CAM_KEY = {"A": "mono_2", "B": "mono_1"}
IMU_KEY = {"A": "left_hand", "B": "right_hand"}


def load_calib_640(grip):
    c = json.load(open(f"{SAMPLES}/mumi_mobile_umi_test_3_ep1/calibration/in_take_charuco/calibration.json"))
    fe = c["intrinsics"][CAM_KEY[grip]]["fisheye"]
    K = np.array(fe["K"], dtype=np.float64)
    K[:2, :] /= 3.0  # 1920x1200 -> 640x400
    D = np.array(fe["D"], dtype=np.float64)
    return K, D


def undistort_kb_rays(pts_px, K, D):
    """Exact Newton-Raphson inversion of Kannala-Brandt fisheye model.
    Returns unit 3D rays (N, 3) in camera frame (z > 0)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xd = (pts_px[:, 0] - cx) / fx
    yd = (pts_px[:, 1] - cy) / fy
    rd = np.hypot(xd, yd)
    k1, k2, k3, k4 = D
    theta = rd.copy()
    for _ in range(12):
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        f = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - rd
        df = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8
        step = f / np.maximum(df, 1e-8)
        theta = np.clip(theta - step, 0.0, np.pi * 0.49)
    scale = np.where(rd > 1e-10, np.sin(theta) / np.maximum(rd, 1e-10), 1.0)
    ux = xd * scale
    uy = yd * scale
    uz = np.cos(theta)
    rays = np.column_stack([ux, uy, uz])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return rays


def project_kb(X_cam, K, D):
    """Project 3D points in camera frame (N, 3) -> pixel coords (N, 2) via Kannala-Brandt."""
    x, y, z = X_cam[:, 0], X_cam[:, 1], X_cam[:, 2]
    r = np.hypot(x, y)
    theta = np.arctan2(r, z)
    t2 = theta * theta
    theta_d = theta * (1.0 + D[0]*t2 + D[1]*t2**2 + D[2]*t2**3 + D[3]*t2**4)
    s = np.where(r > 1e-10, theta_d / np.maximum(r, 1e-10), 1.0)
    u = K[0, 0] * (x * s) + K[0, 2]
    v = K[1, 1] * (y * s) + K[1, 2]
    return np.column_stack([u, v])


def load_video_gray(grip, off, n):
    vid = f"{VID_DIR}/observation.images.wrist_{grip}/chunk-000/file-000.mp4"
    cap = cv2.VideoCapture(vid)
    cap.set(cv2.CAP_PROP_POS_FRAMES, off)
    frames = []
    for _ in range(n):
        ok, im = cap.read()
        if not ok:
            raise RuntimeError(f"Failed reading frame from {vid}")
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    cap.release()
    return frames


def integrate_gyro_steps(t_imu, gyro, t_frames, bias=np.zeros(3)):
    n = len(t_frames)
    dRs = np.zeros((n - 1, 3, 3))
    idx = np.searchsorted(t_imu, t_frames)
    for k in range(n - 1):
        i0 = max(0, idx[k] - 1)
        i1 = min(len(t_imu) - 1, idx[k + 1] + 1)
        t0, t1 = t_frames[k], t_frames[k + 1]
        R = np.eye(3)
        for i in range(i0, i1):
            a = max(t_imu[i], t0)
            b = min(t_imu[i + 1], t1)
            if b <= a:
                continue
            dt = b - a
            w = 0.5 * (gyro[i] + gyro[i + 1]) - bias
            R = R @ Rot.from_rotvec(w * dt).as_matrix()
        dRs[k] = R
    return dRs


def fit_gyro_and_bridge(R_G, t_imu, gyro, t_frames, non_hold, hold_windows):
    """Fit (td, R_gi, bias) on non-holdout frames ONLY; return bridged rotations R_G_est."""
    dR_g = R_G[:-1].swapaxes(1, 2) @ R_G[1:]
    valid = non_hold[:-1] & non_hold[1:]
    w_g = Rot.from_matrix(dR_g[valid]).as_rotvec()
    dt_med = np.median(np.diff(t_frames))

    best = None
    for td in np.linspace(-10, 10, 21):
        tf = t_frames + td * 1e-3
        dR_i = integrate_gyro_steps(t_imu, gyro, tf, bias=np.zeros(3))
        w_i = Rot.from_matrix(dR_i[valid]).as_rotvec()
        b = np.zeros(3)
        for _ in range(4):
            X = w_i - b * dt_med
            U, _, Vt = np.linalg.svd(w_g.T @ X)
            D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
            R_gi = U @ D @ Vt
            err_i = (R_gi.T @ w_g.T).T - w_i
            b = -np.mean(err_i, axis=0) / dt_med
        dR_i = integrate_gyro_steps(t_imu, gyro, tf, bias=b)
        pred = R_gi @ dR_i[valid] @ R_gi.T
        dR = pred.swapaxes(1, 2) @ dR_g[valid]
        ang = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
        med = float(np.median(ang))
        if best is None or med < best[0]:
            best = (med, td, R_gi, b, dR_i)
    med, td, R_gi, bias, dR_i = best

    R_est = R_G.copy()
    for (a, b_end) in hold_windows:
        R_fwd = np.zeros((b_end - a + 2, 3, 3))
        R_fwd[0] = R_G[a - 1]
        for k in range(a - 1, b_end):
            R_fwd[k - (a - 1) + 1] = R_fwd[k - (a - 1)] @ (R_gi @ dR_i[k] @ R_gi.T)
        d_end = Rot.from_matrix(R_fwd[-1].T @ R_G[b_end]).as_rotvec()
        L = float(b_end - (a - 1))
        for i in range(b_end - a):
            frac = (i + 1) / L
            R_est[a + i] = R_fwd[i + 1] @ Rot.from_rotvec(frac * d_end).as_matrix()
    return R_est, td, R_gi, bias, med


def triangulate_rays(centers, dirs):
    """Linear least-squares intersection of 3D rays (c_i, d_i unit vectors).
    min_X sum_i ||(I - d_i d_i^T)(X - c_i)||^2."""
    I = np.eye(3)
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, d in zip(centers, dirs):
        P = I - np.outer(d, d)
        A += P
        b += P @ c
    try:
        X = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    return X


def estimate_Rgc_initial(frames, kf_idx, R_G, K, D, mask_x):
    """Estimate initial R_gc (camera -> gripper) from Essential matrix rotations vs gripper rotations."""
    sift = cv2.SIFT_create(nfeatures=1000)
    mask = np.zeros((400, 640), dtype=np.uint8)
    mask[:, :mask_x] = 255
    feats = {}
    for fi in kf_idx:
        kps, desc = sift.detectAndCompute(frames[fi], mask)
        if desc is not None and len(kps) >= 30:
            pts = np.array([kp.pt for kp in kps], dtype=np.float64)
            rays = undistort_kb_rays(pts, K, D)
            feats[fi] = (pts, rays, desc)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    w_cam_list, w_g_list = [], []
    kf_valid = [fi for fi in kf_idx if fi in feats]
    for i in range(len(kf_valid) - 1):
        for step in (1, 2, 3):
            if i + step >= len(kf_valid):
                continue
            f1, f2 = kf_valid[i], kf_valid[i + step]
            dR_g = R_G[f1].T @ R_G[f2]
            ang_g = np.degrees(np.linalg.norm(Rot.from_matrix(dR_g).as_rotvec()))
            if ang_g < 4.0 or ang_g > 35.0:
                continue
            _, r1, d1 = feats[f1]
            _, r2, d2 = feats[f2]
            ms = bf.knnMatch(d1, d2, k=2)
            good = [m for m, n in ms if m.distance < 0.75 * n.distance and r1[m.queryIdx, 2] > 0.25 and r2[m.trainIdx, 2] > 0.25]
            if len(good) < 25:
                continue
            p1 = r1[[m.queryIdx for m in good], :2] / r1[[m.queryIdx for m in good], 2:3]
            p2 = r2[[m.trainIdx for m in good], :2] / r2[[m.trainIdx for m in good], 2:3]
            try:
                E, inl = cv2.findEssentialMat(p1, p2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=0.004)
            except cv2.error:
                continue
            if E is None or inl is None or int(inl.sum()) < 20:
                continue
            n_in, R_21, _, _ = cv2.recoverPose(E, p1, p2, np.eye(3), mask=inl)
            if n_in < 18:
                continue
            # Camera motion: X_c2 = R_21 X_c1 + t => R_c1^T R_c2 = R_21^T
            dR_c = R_21.T
            ang_c = np.degrees(np.linalg.norm(Rot.from_matrix(dR_c).as_rotvec()))
            if abs(ang_c - ang_g) > 5.0:
                continue
            w_cam_list.append(Rot.from_matrix(dR_c).as_rotvec())
            w_g_list.append(Rot.from_matrix(dR_g).as_rotvec())
    w_c = np.array(w_cam_list)
    w_g = np.array(w_g_list)
    # w_g ≈ R_gc @ w_c  (since R_G @ R_gc = R_C => dR_g = R_gc dR_c R_gc^T)
    U, _, Vt = np.linalg.svd(w_g.T @ w_c)
    Dmat = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R_gc = U @ Dmat @ Vt
    # Refine with IRLS
    for _ in range(5):
        pred = (R_gc @ w_c.T).T
        res = np.linalg.norm(pred - w_g, axis=1)
        med = np.median(res)
        ok = res < max(2.5 * med, 0.02)
        if ok.sum() < 10:
            break
        U, _, Vt = np.linalg.svd(w_g[ok].T @ w_c[ok])
        Dmat = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R_gc = U @ Dmat @ Vt
    err_deg = np.degrees(np.linalg.norm((R_gc @ w_c.T).T - w_g, axis=1))
    print(f"    Init R_gc from {len(w_c)} pairs: med rotvec resid = {np.median(err_deg):.2f} deg")
    return R_gc, feats


def build_tracks_and_calibrate_Tgc(frames, non_hold_idx, p_G, R_G, K, D, mask_x, stride=5):
    """Build multi-view SIFT tracks on non-holdout frames, jointly calibrate 6-DoF T_gc + 3D map {X_j}."""
    kf_idx = non_hold_idx[::stride]
    R_gc_init, feats = estimate_Rgc_initial(frames, kf_idx, R_G, K, D, mask_x)
    kf_valid = [fi for fi in kf_idx if fi in feats]

    # Build tracks via pairwise matching across nearby + revisit keyframes (by gripper pose proximity!)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    # Union-find over (kf_i, kp_idx)
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Choose candidate pairs: sequential (1, 2, 4, 8) + spatial nearest neighbors with different times
    pos_kf = np.array([p_G[fi] for fi in kf_valid])
    R_kf = np.array([R_G[fi] for fi in kf_valid])
    pair_set = set()
    nk = len(kf_valid)
    for i in range(nk):
        for s in (1, 2, 4, 8):
            if i + s < nk:
                pair_set.add((i, i + s))
        # Also top-4 spatial/angular neighbors at least 10 kf away
        dists = np.linalg.norm(pos_kf - pos_kf[i], axis=1)
        # Orientation angle
        dR = R_kf[i].T @ R_kf
        angs = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
        score = dists + 0.005 * angs
        order = np.argsort(score)
        added = 0
        for j in order:
            if abs(j - i) >= 10 and dists[j] < 0.25 and angs[j] < 35.0:
                pair_set.add((min(i, j), max(i, j)))
                added += 1
                if added >= 4:
                    break

    # Match pairs with geometric verification (known R_gc_init, E-matrix or F-RANSAC)
    n_pairs_ok = 0
    for (i, j) in sorted(pair_set):
        f1, f2 = kf_valid[i], kf_valid[j]
        _, r1, d1 = feats[f1]
        _, r2, d2 = feats[f2]
        ms = bf.knnMatch(d1, d2, k=2)
        good = [m for m, n in ms if m.distance < 0.72 * n.distance and r1[m.queryIdx, 2] > 0.25 and r2[m.trainIdx, 2] > 0.25]
        if len(good) < 15:
            continue
        p1 = r1[[m.queryIdx for m in good], :2] / r1[[m.queryIdx for m in good], 2:3]
        p2 = r2[[m.trainIdx for m in good], :2] / r2[[m.trainIdx for m in good], 2:3]
        try:
            E, inl = cv2.findEssentialMat(p1, p2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=0.005)
        except cv2.error:
            continue
        if E is None or inl is None or int(inl.sum()) < 15:
            continue
        n_pairs_ok += 1
        inl_flat = inl.ravel().astype(bool)
        for m, ok in zip(good, inl_flat):
            if ok:
                union((f1, m.queryIdx), (f2, m.trainIdx))

    # Group into tracks
    tracks_raw = {}
    for node in list(parent.keys()):
        r = find(node)
        tracks_raw.setdefault(r, []).append(node)

    # Filter tracks: unique frame per track, >= 3 views, sufficient parallax, valid triangulation
    tracks = []  # list of [(fi, kp_idx), ...]
    X_init = []
    t_gc0 = np.zeros(3)
    for nodes in tracks_raw.values():
        by_f = {}
        for fi, ki in nodes:
            if fi not in by_f:
                by_f[fi] = ki
        if len(by_f) < 3:
            continue
        obs = sorted(by_f.items())
        centers = [p_G[fi] + R_G[fi] @ t_gc0 for fi, _ in obs]
        dirs = [R_G[fi] @ R_gc_init @ feats[fi][1][ki] for fi, ki in obs]
        # Check max parallax angle
        D_arr = np.array(dirs)
        dots = np.clip(D_arr @ D_arr.T, -1, 1)
        max_ang = np.degrees(np.arccos(dots.min()))
        if max_ang < 4.0:
            continue
        X = triangulate_rays(centers, dirs)
        if X is None:
            continue
        # Check cheirality and reprojection error
        valid_obs = []
        for (fi, ki), c, d in zip(obs, centers, dirs):
            Xc = (R_G[fi] @ R_gc_init).T @ (X - c)
            if Xc[2] < 0.12 or Xc[2] > 8.0:
                continue
            uv = project_kb(Xc[None, :], K, D)[0]
            err = np.linalg.norm(uv - feats[fi][0][ki])
            if err < 15.0:
                valid_obs.append((fi, ki))
        if len(valid_obs) >= 3:
            tracks.append(valid_obs)
            X_init.append(X)

    X_init = np.array(X_init, dtype=np.float64)
    print(f"    Tracks built: {len(tracks)} (from {n_pairs_ok}/{len(pair_set)} verified pairs, {len(kf_valid)} KFs)")

    # Subsample up to 600 longest tracks for super-fast T_gc calibration BA
    order = np.argsort([-len(tr) for tr in tracks])
    cal_idx = order[:min(600, len(tracks))]
    cal_tracks = [tracks[i] for i in cal_idx]
    X_cal = X_init[cal_idx].copy()

    obs_fi, obs_tr, obs_uv = [], [], []
    for ti, tr in enumerate(cal_tracks):
        for fi, ki in tr:
            obs_fi.append(fi)
            obs_tr.append(ti)
            obs_uv.append(feats[fi][0][ki])
    obs_fi = np.array(obs_fi)
    obs_tr = np.array(obs_tr)
    obs_uv = np.array(obs_uv)
    n_pts = len(cal_tracks)
    n_obs = len(obs_fi)

    # Sparse Jacobian structure: params = [rotvec(3), t_gc(3), X_0(3), ..., X_{n-1}(3)]
    A_sp = lil_matrix((2 * n_obs, 6 + 3 * n_pts), dtype=int)
    rows = np.arange(n_obs)
    A_sp[2 * rows, 0:6] = 1
    A_sp[2 * rows + 1, 0:6] = 1
    for j in range(3):
        A_sp[2 * rows, 6 + 3 * obs_tr + j] = 1
        A_sp[2 * rows + 1, 6 + 3 * obs_tr + j] = 1

    R_G_obs = R_G[obs_fi]
    p_G_obs = p_G[obs_fi]

    def residuals(params):
        dR = Rot.from_rotvec(params[:3]).as_matrix()
        R_gc = R_gc_init @ dR
        t_gc = params[3:6]
        X = params[6:].reshape(n_pts, 3)
        # Camera pose: R_C = R_G @ R_gc, c = p_G + R_G @ t_gc
        # X_cam = R_gc^T @ (R_G^T @ (X - p_G) - t_gc)
        diff = X[obs_tr] - p_G_obs
        in_g = np.einsum("nji,nj->ni", R_G_obs, diff) - t_gc[None, :]
        X_cam = in_g @ R_gc  # since R_gc^T @ v = v @ R_gc
        # Guard behind camera
        X_cam_safe = X_cam.copy()
        X_cam_safe[:, 2] = np.maximum(X_cam_safe[:, 2], 0.05)
        uv = project_kb(X_cam_safe, K, D)
        return (uv - obs_uv).ravel()

    x0 = np.concatenate([np.zeros(3), np.zeros(3), X_cal.ravel()])
    t0 = time.time()
    res = least_squares(residuals, x0, jac_sparsity=A_sp, loss="huber", f_scale=2.0,
                        max_nfev=40, verbose=0)
    R_gc_opt = R_gc_init @ Rot.from_rotvec(res.x[:3]).as_matrix()
    t_gc_opt = res.x[3:6]
    px_err = np.linalg.norm(res.fun.reshape(-1, 2), axis=1)
    print(f"    T_gc BA ({time.time()-t0:.1f}s, {n_pts} pts, {n_obs} obs): "
          f"t_gc = {np.round(t_gc_opt*1000, 1)} mm (|{np.linalg.norm(t_gc_opt)*1000:.1f}| mm), "
          f"reproj med = {np.median(px_err):.2f} px, p90 = {np.percentile(px_err, 90):.2f} px")

    # Now re-triangulate ALL tracks cleanly with the calibrated T_gc_opt and build descriptor database!
    map_X = []
    map_desc = []
    map_obs_count = []
    for tr in tracks:
        centers = [p_G[fi] + R_G[fi] @ t_gc_opt for fi, _ in tr]
        dirs = [R_G[fi] @ R_gc_opt @ feats[fi][1][ki] for fi, ki in tr]
        X = triangulate_rays(centers, dirs)
        if X is None:
            continue
        # 3-step Gauss-Newton refinement on pixel reprojection
        ok_obs = []
        for fi, ki in tr:
            Xc = R_gc_opt.T @ (R_G[fi].T @ (X - p_G[fi]) - t_gc_opt)
            if Xc[2] < 0.10 or Xc[2] > 10.0:
                continue
            uv = project_kb(Xc[None, :], K, D)[0]
            if np.linalg.norm(uv - feats[fi][0][ki]) < 3.0:
                ok_obs.append((fi, ki))
        if len(ok_obs) < 3:
            continue
        # Re-triangulate from inliers only
        centers = [p_G[fi] + R_G[fi] @ t_gc_opt for fi, _ in ok_obs]
        dirs = [R_G[fi] @ R_gc_opt @ feats[fi][1][ki] for fi, ki in ok_obs]
        X = triangulate_rays(centers, dirs)
        if X is None:
            continue
        # Keep representative descriptors (up to 3 spread across the track)
        step_d = max(1, len(ok_obs) // 3)
        for fi, ki in ok_obs[::step_d][:3]:
            map_X.append(X)
            map_desc.append(feats[fi][2][ki])
            map_obs_count.append(len(ok_obs))

    map_X = np.array(map_X, dtype=np.float64)
    map_desc = np.array(map_desc, dtype=np.float32)
    print(f"    Final static map: {len(map_X)} descriptor-3D entries (from {len(set(map(tuple, map_X)))} unique 3D pts)")
    return R_gc_opt, t_gc_opt, map_X, map_desc


def localize_known_rot_ransac(rays_cam, X_world, R_C_prior, K, D, pts_px, thresh_px=5.0, n_iter=300, prior_deg=2.5):
    """2-point RANSAC for camera center c using gyro prior R_C_prior (for robust outlier rejection),
    followed by full 6-DoF (dR, c) Huber refinement with a soft gyro rotation prior!
    Returns (c_opt, R_C_opt, n_inliers, med_px_err) or (None, None, 0, inf)."""
    n = len(rays_cam)
    if n < 4:
        return None, None, 0, np.inf
    dirs_w = (R_C_prior @ rays_cam.T).T  # (n, 3) unit rays in world
    rng = np.random.default_rng(42)
    best_inl = None
    best_cnt = 0
    best_c = None

    I = np.eye(3)
    Ps = I[None, :, :] - dirs_w[:, :, None] * dirs_w[:, None, :]
    bs = np.einsum("nij,nj->ni", Ps, X_world)

    for _ in range(min(n_iter, n * (n - 1) // 2)):
        i, j = rng.choice(n, size=2, replace=False)
        A = Ps[i] + Ps[j]
        if np.linalg.cond(A) > 1e6:
            continue
        c = np.linalg.solve(A, bs[i] + bs[j])
        X_cam = (X_world - c[None, :]) @ R_C_prior
        valid_z = X_cam[:, 2] > 0.08
        if valid_z.sum() <= best_cnt:
            continue
        uv = np.full((n, 2), 1e6)
        uv[valid_z] = project_kb(X_cam[valid_z], K, D)
        err = np.linalg.norm(uv - pts_px, axis=1)
        inl = valid_z & (err < thresh_px)
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl
            best_c = c

    if best_cnt < 5:
        return None, None, best_cnt, np.inf

    # Full 6-DoF Huber refinement of (dR, c) with soft gyro rotation prior (w_rot = 1 / prior_rad, scaled to ~1 px)
    idx = np.where(best_inl)[0]
    Xi = X_world[idx]
    uvi = pts_px[idx]
    w_rot = 1.5 / np.radians(prior_deg)  # 1 prior_deg deviation = 1.5 px equivalent residual

    def res_6dof(x):
        dR = Rot.from_rotvec(x[:3]).as_matrix()
        R_C = R_C_prior @ dR
        c = x[3:6]
        Xc = (Xi - c[None, :]) @ R_C
        Xc[:, 2] = np.maximum(Xc[:, 2], 0.05)
        reproj = (project_kb(Xc, K, D) - uvi).ravel()
        return np.concatenate([reproj, w_rot * x[:3]])

    sol = least_squares(res_6dof, np.concatenate([np.zeros(3), best_c]), loss="huber", f_scale=1.5, max_nfev=30)
    R_C_opt = R_C_prior @ Rot.from_rotvec(sol.x[:3]).as_matrix()
    c_opt = sol.x[3:6]
    # Re-evaluate all correspondences at refined pose with tight 2.5 px threshold and refit once!
    X_cam_all = (X_world - c_opt[None, :]) @ R_C_opt
    vz = X_cam_all[:, 2] > 0.08
    uv_all = np.full((n, 2), 1e6)
    uv_all[vz] = project_kb(X_cam_all[vz], K, D)
    inl2 = vz & (np.linalg.norm(uv_all - pts_px, axis=1) < 2.5)
    if int(inl2.sum()) >= 5:
        idx2 = np.where(inl2)[0]
        Xi, uvi = X_world[idx2], pts_px[idx2]
        sol = least_squares(res_6dof, sol.x, loss="huber", f_scale=1.5, max_nfev=30)
        R_C_opt = R_C_prior @ Rot.from_rotvec(sol.x[:3]).as_matrix()
        c_opt = sol.x[3:6]
        best_cnt = int(inl2.sum())
    reproj_f = sol.fun[:-3].reshape(-1, 2)
    return c_opt, R_C_opt, best_cnt, float(np.median(np.linalg.norm(reproj_f, axis=1)))


def smooth_window_positions(p_obs, w_obs, p_start, p_end, lam_vel=1.0, lam_acc=20.0):
    """Exact linear MAP smoother over a holdout window [a, b) with anchored endpoints p_start (a-1), p_end (b).
    Variables: p[0..L-1] (in meters), minimizing:
      sum_t w_obs[t] * ||p[t] - p_obs[t]||^2 + lam_acc * sum ||p[t+1] - 2p[t] + p[t-1]||^2
    Note: solved per-axis as a banded linear system (exact global optimum!)."""
    L = len(p_obs)
    # Augmented vector includes fixed boundaries p[-1]=p_start, p[L]=p_end (and p[-2], p[L+1] if desired)
    H = np.zeros((L, L), dtype=np.float64)
    rhs = np.zeros((L, 3), dtype=np.float64)
    # Data terms
    for t in range(L):
        if w_obs[t] > 0:
            H[t, t] += w_obs[t]
            rhs[t] += w_obs[t] * p_obs[t]
    # 1st-diff (small velocity reg for conditioning)
    for t in range(-1, L):
        # p[t+1] - p[t]
        i, j = t, t + 1
        val = lam_vel
        if 0 <= i < L and 0 <= j < L:
            H[i, i] += val; H[j, j] += val; H[i, j] -= val; H[j, i] -= val
        elif i == -1 and 0 <= j < L:
            H[j, j] += val; rhs[j] += val * p_start
        elif 0 <= i < L and j == L:
            H[i, i] += val; rhs[i] += val * p_end
    # 2nd-diff smoothness: p[t-1] - 2 p[t] + p[t+1] for t = 0..L-1
    for t in range(L):
        # coeffs: (t-1, +1), (t, -2), (t+1, +1)
        terms = [(t - 1, 1.0), (t, -2.0), (t + 1, 1.0)]
        const = np.zeros(3)
        free = []
        for idx, coef in terms:
            if idx == -1:
                const += coef * p_start
            elif idx == L:
                const += coef * p_end
            else:
                free.append((idx, coef))
        for i1, c1 in free:
            rhs[i1] -= lam_acc * c1 * const
            for i2, c2 in free:
                H[i1, i2] += lam_acc * c1 * c2
    return np.linalg.solve(H, rhs)


def main():
    t_all = pq.read_table(PARQUET)
    gAw_all = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
    gBw_all = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
    ps_all = np.stack(t_all["pose_source"].to_numpy())

    results = {}
    tgc_summary = {}

    for ep, cfg in EP_CFG.items():
        off, n = cfg["off"], cfg["n"]
        hold = np.zeros(n, dtype=bool)
        for a, b in cfg["hold"]:
            hold[a:b] = True
        traj_L = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")
        t_frames = traj_L["t_rel_s"].to_numpy()
        print(f"\n==================== {ep} (n={n}) ====================")

        for grip, g_all in [("A", gAw_all), ("B", gBw_all)]:
            print(f"\n--- {ep} Gripper {grip} ({CAM_KEY[grip]}) ---")
            P = g_all[off:off+n]
            p_G = P[:, :3]
            R_G = Rot.from_quat(P[:, 3:7]).as_matrix()
            ps = ps_all[off:off+n, 0 if grip == "A" else 1] == 1
            non_hold = (~hold) & ps
            K, D = load_calib_640(grip)

            # 1. Gyro bridged rotations (fit on non-holdout only)
            imu = pq.read_table(f"{cfg['dir']}/imu/{IMU_KEY[grip]}.parquet")
            t_imu = imu["t_rel_s"].to_numpy()
            gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
            R_G_est, td, R_gi, bias, g_med = fit_gyro_and_bridge(R_G, t_imu, gyro, t_frames, non_hold, cfg["hold"])
            print(f"  Gyro: td={td:+.1f} ms, step med={g_med:.3f} deg")

            # 2. Load wrist video frames
            frames = load_video_gray(grip, off, n)

            # 3. Calibrate T_gc + build static 3D map from NON-HOLDOUT frames ONLY
            non_hold_idx = np.where(non_hold)[0]
            stride = 5 if ep == "ep1" else 2
            R_gc, t_gc, map_X, map_desc = build_tracks_and_calibrate_Tgc(
                frames, non_hold_idx, p_G, R_G, K, D, MASK_X[grip], stride=stride
            )
            tgc_summary[f"{ep}_{grip}"] = {
                "t_gc_mm": (t_gc * 1000.0).tolist(),
                "t_gc_norm_mm": float(np.linalg.norm(t_gc) * 1000.0),
                "R_gc": R_gc.tolist(),
            }

            # 4. Localize EVERY holdout frame against the static 3D map using known gyro rotation
            sift = cv2.SIFT_create(nfeatures=1200)
            mask = np.zeros((400, 640), dtype=np.uint8)
            mask[:, :MASK_X[grip]] = 255
            flann = cv2.BFMatcher(cv2.NORM_L2)

            win_results = []
            all_raw_errs = []
            all_sm_errs = []
            for (a, b_end) in cfg["hold"]:
                L = b_end - a
                p_obs = np.zeros((L, 3))
                w_obs = np.zeros(L)
                n_inls = np.zeros(L, dtype=int)
                for i in range(L):
                    fi = a + i
                    kps, desc = sift.detectAndCompute(frames[fi], mask)
                    if desc is None or len(kps) < 10 or len(map_desc) < 10:
                        continue
                    ms = flann.knnMatch(desc, map_desc, k=2)
                    good = [m for m, n2 in ms if m.distance < 0.78 * n2.distance]
                    if len(good) < 4:
                        continue
                    pts = np.array([kps[m.queryIdx].pt for m in good], dtype=np.float64)
                    rays = undistort_kb_rays(pts, K, D)
                    Xw = map_X[[m.trainIdx for m in good]]
                    R_C_prior = R_G_est[fi] @ R_gc
                    c_opt, R_C_opt, cnt, med_px = localize_known_rot_ransac(rays, Xw, R_C_prior, K, D, pts, thresh_px=5.0)
                    if c_opt is not None and cnt >= 6:
                        R_G_opt = R_C_opt @ R_gc.T
                        p_g_est = c_opt - R_G_opt @ t_gc
                        p_obs[i] = p_g_est
                        # Weight proportional to inlier count (capped)
                        w_obs[i] = min(cnt, 40) / 10.0
                        n_inls[i] = cnt
                # Smooth over the window with endpoint anchors (a-1 and b_end)
                p_sm = smooth_window_positions(p_obs, w_obs, p_G[a - 1], p_G[b_end], lam_vel=0.2, lam_acc=15.0)
                err_sm = np.linalg.norm(p_sm - p_G[a:b_end], axis=1) * 1000.0
                has_obs = w_obs > 0
                err_raw = np.linalg.norm(p_obs[has_obs] - p_G[a:b_end][has_obs], axis=1) * 1000.0 if has_obs.any() else np.array([np.nan])
                all_sm_errs.append(err_sm)
                if has_obs.any():
                    all_raw_errs.append(err_raw)
                w_rec = {
                    "win": [a, b_end],
                    "obs_frac": float(has_obs.mean()),
                    "med_inliers": float(np.median(n_inls[has_obs])) if has_obs.any() else 0.0,
                    "raw_med_mm": float(np.median(err_raw)) if has_obs.any() else None,
                    "raw_mean_mm": float(np.mean(err_raw)) if has_obs.any() else None,
                    "sm_mean_mm": float(np.mean(err_sm)),
                    "sm_rms_mm": float(np.sqrt(np.mean(err_sm**2))),
                    "sm_med_mm": float(np.median(err_sm)),
                    "sm_p90_mm": float(np.percentile(err_sm, 90)),
                    "sm_max_mm": float(np.max(err_sm)),
                }
                win_results.append(w_rec)
                print(f"  win [{a:4d},{b_end:4d}): obs={has_obs.mean()*100:5.1f}% (med inl={w_rec['med_inliers']:4.0f}) | "
                      f"raw med={w_rec['raw_med_mm'] if w_rec['raw_med_mm'] is not None else -1:5.1f} mm | "
                      f"SMOOTH mean={w_rec['sm_mean_mm']:5.1f} rms={w_rec['sm_rms_mm']:5.1f} med={w_rec['sm_med_mm']:5.1f} p90={w_rec['sm_p90_mm']:5.1f} max={w_rec['sm_max_mm']:5.1f} mm")

            cat_sm = np.concatenate(all_sm_errs)
            arm_rec = {
                "holdout_mean_mm": float(np.mean(cat_sm)),
                "holdout_rms_mm": float(np.sqrt(np.mean(cat_sm**2))),
                "holdout_med_mm": float(np.median(cat_sm)),
                "holdout_p90_mm": float(np.percentile(cat_sm, 90)),
                "holdout_max_mm": float(np.max(cat_sm)),
                "windows": win_results,
            }
            results[f"{ep}_{grip}"] = arm_rec
            print(f"  >>> {ep} {grip} HOLDOUT TOTAL: mean={arm_rec['holdout_mean_mm']:.1f} mm | "
                  f"RMS={arm_rec['holdout_rms_mm']:.1f} mm | med={arm_rec['holdout_med_mm']:.1f} mm | p90={arm_rec['holdout_p90_mm']:.1f} mm")

    # Cross-episode T_gc consistency check!
    print("\n================ CROSS-EPISODE T_gc CONSISTENCY ================")
    for grip in ("A", "B"):
        t1 = np.array(tgc_summary[f"ep1_{grip}"]["t_gc_mm"])
        t2 = np.array(tgc_summary[f"ep2_{grip}"]["t_gc_mm"])
        R1 = np.array(tgc_summary[f"ep1_{grip}"]["R_gc"])
        R2 = np.array(tgc_summary[f"ep2_{grip}"]["R_gc"])
        dR = R1.T @ R2
        dang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) * 0.5, -1, 1)))
        print(f"  Gripper {grip}: ep1 t_gc={np.round(t1,1)} mm vs ep2 t_gc={np.round(t2,1)} mm | "
              f"|dt|={np.linalg.norm(t1-t2):.1f} mm | dR={dang:.2f} deg")

    out = {"results": results, "t_gc": tgc_summary}
    json.dump(out, open(OUT_DIR / "route_a_results.json", "w"), indent=2)
    print(f"\nSaved to {OUT_DIR / 'route_a_results.json'}")


if __name__ == "__main__":
    main()
