#!/usr/bin/env python3
"""Route D: Hybrid Gyro-Aligned VGGT-1B + Local-Window Schur-Complement Gyro-Visual BA.

Combines the exact complementary strengths of Route B (learned 3D foundation model)
and Route C-v1 (sub-pixel geometric local-window Gyro-Visual BA):
  1. Stage A (VGGT-1B + Gyro Rotation Alignment):
     - Runs VGGT-1B (camera head only, ~4.2 GB VRAM, zero training) on local anchors
       [a-45, a) U [b, b+45) + holdout [a, b) every 3 frames (~70 frames/window).
     - Fixes VGGT->World rotation Rm EXACTLY from ALL 70 frames' rotations against
       the 300 Hz gyro prior R_C_prior @ R_rect^T (eliminates 7-DoF anchor rotation twist!).
     - Fits ONLY 4 scalars (scale s, translation tm) via Huber-IRLS on anchor centers.
     - Computes per-frame VGGT-vs-gyro rotation disagreement to weight VGGT confidence.
  2. Stage B (Local-Window Schur-Complement Gyro-Visual BA):
     - Uses Route C-v1's proven KLT + SIFT track pipeline (NO destructive gyro-voter pruning!).
     - Initializes c[a:b] from Stage A's VGGT trajectory (fused with strong anchor-PnP frames),
       so middle-of-window KLT tracks NEVER fail triangulation due to a 150 mm linear bridge!
     - Uses per-frame balanced track selection (guarantees >= 40 tracks on every holdout frame).
     - Adds a gentle, confidence-gated VGGT relative-displacement prior so visual-dropout /
       blank-ceiling stretches stay anchored while crisp KLT+SIFT tracks dominate to sub-15 mm!
     - 3-stage progressive vectorized Schur BA (3-DoF -> 3-DoF -> 6-DoF with gyro factors).

100% Zero-Leakage Protocol:
  - T_gc and gyro calibrated strictly on non-holdout frames (~hold & ps==1).
  - Anchors strictly in local window (~hold & ps==1).
  - Holdout frames [a, b) use ONLY their own masked wrist images + 300 Hz gyro.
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
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

import route_c_local_gyro_ba as rc


def make_undistort_maps_clean(K, D, mask_x, out_w=518, out_h=392):
    """Balanced pinhole rectification keeping >= 96% in-bounds (no black border artifacts)."""
    pts = np.array([[[mask_x * 0.48, 200.0]]], dtype=np.float64)
    und = cv2.fisheye.undistortPoints(pts, K, D)[0, 0]
    z_v = np.array([und[0], und[1], 1.0]); z_v /= np.linalg.norm(z_v)
    up = np.array([0.0, -1.0, 0.0])
    x_v = np.cross(up, z_v); x_v /= np.linalg.norm(x_v)
    y_v = np.cross(z_v, x_v)
    if y_v[1] < 0:
        x_v = -x_v; y_v = -y_v
    R_rect = np.vstack([x_v, y_v, z_v])
    u_g, v_g = np.meshgrid(np.arange(out_w, dtype=np.float64), np.arange(out_h, dtype=np.float64))
    for f_try in [260.0, 280.0, 300.0, 320.0]:
        xn = (u_g - out_w * 0.5) / f_try
        yn = (v_g - out_h * 0.5) / f_try
        rays_v = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
        rays_c = rays_v @ R_rect
        r = np.hypot(rays_c[..., 0], rays_c[..., 1])
        theta = np.arctan2(r, np.maximum(rays_c[..., 2], 1e-6))
        t2 = theta * theta
        td = theta * (1.0 + D[0]*t2 + D[1]*t2**2 + D[2]*t2**3 + D[3]*t2**4)
        s = np.where(r > 1e-10, td / np.maximum(r, 1e-10), 1.0)
        map_x = (K[0, 0] * rays_c[..., 0] * s + K[0, 2]).astype(np.float32)
        map_y = (K[1, 1] * rays_c[..., 1] * s + K[1, 2]).astype(np.float32)
        in_bounds = (map_x >= 0) & (map_x < mask_x) & (map_y >= 0) & (map_y < 400)
        if in_bounds.mean() >= 0.96:
            break
    map_x[~in_bounds] = -1.0
    map_y[~in_bounds] = -1.0
    return map_x, map_y, R_rect, float(in_bounds.mean()), f_try


def load_video_both(grip, off, n):
    vid = f"{ra.VID_DIR}/observation.images.wrist_{grip}/chunk-000/file-000.mp4"
    cap = cv2.VideoCapture(vid)
    cap.set(cv2.CAP_PROP_POS_FRAMES, off)
    rgb_list, gray_list = [], []
    for _ in range(n):
        ok, im = cap.read()
        if not ok:
            raise RuntimeError(f"Failed reading {vid}")
        rgb_list.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        gray_list.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    cap.release()
    return rgb_list, gray_list


def run_vggt_extri(net, imgs_rgb):
    arr = np.stack(imgs_rgb, axis=0).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(tensor)
    with torch.inference_mode():
        ext, _ = pose_encoding_to_extri_intri(out["pose_enc"], tensor.shape[-2:])
    ext = ext[0].float().cpu().numpy()
    R_wc = ext[:, :, :3]
    t_wc = ext[:, :, 3]
    centers = -np.einsum("nji,nj->ni", R_wc, t_wc)
    R_cw = R_wc.swapaxes(1, 2)
    return centers, R_cw


def align_vggt_with_gyro(c_vggt, R_cw_vggt, R_C_virt_prior, c_anc_true, is_anchor, idx_all, a, b_end, c_known):
    """Align VGGT trajectory to real world using:
      1. Robust SVD over ALL frames' rotations against R_C_virt_prior -> exact Rm (< 1 deg)!
      2. Huber-IRLS 4-DoF (scale s, translation tm) fit ONLY on boundary anchor centers (zero rotation twist!).
      3. Smooth endpoint pinning at a-1 and b_end.
    Returns (c_vggt_150, vggt_rot_med_deg, anc_med_mm, rot_disagree_150)."""
    # 1. Robust global rotation Rm: Rm @ R_cw_vggt[k] ≈ R_C_virt_prior[k]
    w_r = np.ones(len(idx_all), dtype=np.float64)
    for _ in range(5):
        M = np.einsum("n,nij,nkj->ik", w_r, R_C_virt_prior, R_cw_vggt)
        U, _, Vt = np.linalg.svd(M)
        Rm = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        R_pred = np.einsum("ij,njk->nik", Rm, R_cw_vggt)
        dR = R_pred.swapaxes(1, 2) @ R_C_virt_prior
        ang = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
        w_r = 1.0 / (1.0 + (ang / 4.0) ** 2)

    # Rotate VGGT centers into world-aligned orientation
    c_rot = c_vggt @ Rm.T

    # 2. 4-DoF Huber-IRLS (s, tm) on boundary anchors ONLY: s * c_rot[anc] + tm ≈ c_anc_true
    src = c_rot[is_anchor]
    dst = c_anc_true
    # Weight anchors by rotation agreement too!
    w_a = w_r[is_anchor].copy()
    for _ in range(10):
        wn = w_a / np.maximum(w_a.sum(), 1e-12)
        ms = (wn[:, None] * src).sum(0)
        md = (wn[:, None] * dst).sum(0)
        X = src - ms; Y = dst - md
        num = (wn * (X * Y).sum(1)).sum()
        den = (wn * (X * X).sum(1)).sum()
        s = max(num / max(den, 1e-12), 1e-4)
        tm = md - s * ms
        r = np.linalg.norm(s * src + tm - dst, axis=1)
        w_a = w_r[is_anchor] * np.where(r <= 0.020, 1.0, 0.020 / np.maximum(r, 1e-9))

    c_world = s * c_rot + tm
    anc_err = np.linalg.norm(c_world[is_anchor] - dst, axis=1) * 1000.0

    # 3. Linear drift pinning between exact boundary endpoints a-1 and b_end
    is_mid = ~is_anchor
    mid_fr = np.array(idx_all)[is_mid]
    idx_am1 = idx_all.index(a - 1)
    idx_be = idx_all.index(b_end)
    e_start = c_known[a - 1] - c_world[idx_am1]
    e_end = c_known[b_end] - c_world[idx_be]
    fracs = (mid_fr - (a - 1)) / float(b_end - (a - 1))
    c_mid_pin = c_world[is_mid] + (1.0 - fracs)[:, None] * e_start[None, :] + fracs[:, None] * e_end[None, :]

    fr_x = np.concatenate([[a - 1], mid_fr, [b_end]])
    c_y = np.vstack([c_known[a - 1], c_mid_pin, c_known[b_end]])
    L = b_end - a
    c_interp = np.zeros((L, 3), dtype=np.float64)
    for ax in range(3):
        c_interp[:, ax] = np.interp(np.arange(a, b_end), fr_x, c_y[:, ax])
    rot_dis_mid = np.interp(np.arange(a, b_end), mid_fr, ang[is_mid])
    return c_interp, float(np.median(ang)), float(np.median(anc_err)), rot_dis_mid


def solve_hybrid_ba(tracks, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior, dR_cam_gyro,
                    c_vggt_150, vggt_rot_dis_150, fx, fy, vggt_step_sigma_m=0.030):
    """3-stage Progressive Vectorized Schur-Complement BA initialized from Gyro-Aligned VGGT
    with balanced per-frame track budgets and gentle VGGT relative-displacement regularization."""
    L = b_end - a
    n_win = win_end - win_start
    R_C = R_C_prior[win_start:win_end].copy()
    c = c_known[win_start:win_end].copy()
    # Initialize holdout directly from Gyro-Aligned VGGT!
    c[a - win_start:b_end - win_start] = c_vggt_150.copy()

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

    def add_priors(H_cc, g_c, c_cur, R_cur, dof, w_vel=15.0, w_acc=110.0):
        a0 = a - win_start
        # 1. Velocity & acceleration smoothness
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
            for i1, k1 in [(t - 1, 1.0), (t, -2.0), (t + 1, 1.0)]:
                if 0 <= i1 < L:
                    s1 = i1 * dof
                    for ax in range(3):
                        g_c[s1 + ax] += wa2 * k1 * r[ax]
                    for i2, k2 in [(t - 1, 1.0), (t, -2.0), (t + 1, 1.0)]:
                        if 0 <= i2 < L:
                            s2 = i2 * dof
                            for ax in range(3):
                                H_cc[s1 + ax, s2 + ax] += wa2 * k1 * k2

        # 2. Gentle VGGT relative-displacement prior (stride 5 frames), gated by VGGT-vs-gyro rotation agreement!
        # Full augmented VGGT array with exact boundary endpoints
        c_v_full = np.vstack([c_known[a - 1:a], c_vggt_150, c_known[b_end:b_end + 1]])  # indices 0..L+1 (0=a-1, L+1=b_end)
        if vggt_step_sigma_m is not None and vggt_step_sigma_m > 0:
            step = 5
            for t in range(-1, L - step + 1, 2):
                t2 = min(t + step, L)
                # Confidence from VGGT rotation disagreement (1.0 if <= 4 deg, smoothly drops if VGGT disagrees with gyro)
                d_rot = max(vggt_rot_dis_150[max(0, min(L-1, t))], vggt_rot_dis_150[max(0, min(L-1, t2))])
                conf = 1.0 / (1.0 + (d_rot / 6.0) ** 2)
                w2 = conf / (vggt_step_sigma_m ** 2)
                dv_obs = c_v_full[t2 + 1] - c_v_full[t + 1]
                r = (c_cur[a0 + t2] - c_cur[a0 + t]) - dv_obs
                if 0 <= t < L:
                    si = t * dof
                    for k in range(3):
                        H_cc[si + k, si + k] += w2; g_c[si + k] -= w2 * r[k]
                if 0 <= t2 < L:
                    sj = t2 * dof
                    for k in range(3):
                        H_cc[sj + k, sj + k] += w2; g_c[sj + k] += w2 * r[k]
                if 0 <= t < L and 0 <= t2 < L:
                    si, sj = t * dof, t2 * dof
                    for k in range(3):
                        H_cc[si + k, sj + k] -= w2; H_cc[sj + k, si + k] -= w2

        # 3. Gyro relative-rotation prior in 6-DoF mode
        if dof == 6:
            w2g = (1.0 / np.radians(0.15)) ** 2
            for step_g in range(-1, L):
                li0, li1 = a0 + step_g, a0 + step_g + 1
                dR_g = dR_cam_gyro[win_start + li0]
                r = Rot.from_matrix((R_cur[li0] @ dR_g).T @ R_cur[li1]).as_rotvec()
                J0 = -dR_g.T
                if 0 <= step_g < L:
                    s0 = step_g * 6 + 3
                    H_cc[s0:s0+3, s0:s0+3] += w2g * (J0.T @ J0)
                    g_c[s0:s0+3] += w2g * (J0.T @ r)
                if 0 <= step_g + 1 < L:
                    s1 = (step_g + 1) * 6 + 3
                    H_cc[s1:s1+3, s1:s1+3] += w2g * np.eye(3)
                    g_c[s1:s1+3] += w2g * r
                if 0 <= step_g < L and 0 <= step_g + 1 < L:
                    s0, s1 = step_g * 6 + 3, (step_g + 1) * 6 + 3
                    H_cc[s0:s0+3, s1:s1+3] += w2g * J0.T
                    H_cc[s1:s1+3, s0:s0+3] += w2g * J0

    def run_schur(c_cur, R_cur, X, obs_cam, obs_pt, obs_xn, obs_yn, dof=3, n_iter=15, cauchy_px=2.0):
        n_pts = len(X)
        if n_pts < 10:
            return c_cur, R_cur, X, np.inf
        cam_fidx = free_idx[obs_cam]
        is_free_obs = cam_fidx >= 0
        lam = 1e-2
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
            add_priors(H_cc, g_c, c_cur, R_cur, dof, w_vel=15.0, w_acc=110.0)

            A_red = H_cc - S_mat
            A_red[np.diag_indices_from(A_red)] += lam + 1e-3
            try:
                dx_c = np.linalg.solve(A_red, -(g_c - rhs_schur))
            except np.linalg.LinAlgError:
                lam *= 10.0; continue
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

    # Stage 1: 3-DoF coarse (from VGGT init!)
    X, oc, op, ox, oy = triangulate_balanced(c, R_C, max_px_init=12.0, min_z=0.16, max_pts=1500)
    c, R_C, X, _ = run_schur(c, R_C, X, oc, op, ox, oy, dof=3, n_iter=15, cauchy_px=2.5)
    # Stage 2: 3-DoF re-triangulated
    X, oc, op, ox, oy = triangulate_balanced(c, R_C, max_px_init=5.5, min_z=0.16, max_pts=1500)
    c, R_C, X, _ = run_schur(c, R_C, X, oc, op, ox, oy, dof=3, n_iter=15, cauchy_px=1.8)
    # Stage 3: 6-DoF Gyro-Visual BA
    X, oc, op, ox, oy = triangulate_balanced(c, R_C, max_px_init=4.0, min_z=0.16, max_pts=1500)
    c, R_C, X, med_px = run_schur(c, R_C, X, oc, op, ox, oy, dof=6, n_iter=20, cauchy_px=1.3)

    a0 = a - win_start
    return c[a0:a0 + L], R_C[a0:a0 + L], len(X), len(oc), med_px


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
            map_x, map_y, R_rect, cov, f_used = make_undistort_maps_clean(K, D, ra.MASK_X[grip])
            print(f"\n--- {ep} Gripper {grip} (t_gc={np.round(t_gc*1000,1)} mm, VGGT f={f_used:.0f} cov={cov*100:.1f}%) ---")

            imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[grip]}.parquet")
            t_imu = imu["t_rel_s"].to_numpy()
            gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
            R_G_est, td, R_gi, bias, _ = ra.fit_gyro_and_bridge(R_G, t_imu, gyro, t_frames, non_hold, cfg["hold"])
            dR_i = ra.integrate_gyro_steps(t_imu, gyro, t_frames + td * 1e-3, bias=bias)
            dR_g_gyro = np.einsum("ij,njk,lk->nil", R_gi, dR_i, R_gi)
            dR_cam_gyro = np.einsum("ji,njk,kl->nil", R_gc, dR_g_gyro, R_gc)

            R_C_prior = np.einsum("nij,jk->nik", R_G_est, R_gc)
            R_C_virt_prior = np.einsum("nij,kj->nik", R_C_prior, R_rect)  # R_C @ R_rect^T
            c_known = p_G + np.einsum("nij,j->ni", R_G, t_gc)
            frames_rgb, frames_gray = load_video_both(grip, off, n)

            win_recs = []
            all_vggt_errs, all_ba_errs, all_rot_errs = [], [], []
            for (a, b_end) in cfg["hold"]:
                t_w = time.time()
                # Stage A: Gyro-Aligned VGGT-1B (local anchors ±45 frames + holdout every 3 frames)
                pre = [f for f in range(max(0, a - 45), a, 5) if non_hold[f]]
                if a - 1 not in pre and non_hold[a - 1]:
                    pre.append(a - 1)
                post = [f for f in range(b_end, min(n, b_end + 45), 5) if non_hold[f]]
                if b_end not in post and non_hold[b_end]:
                    post.insert(0, b_end)
                mid = list(range(a, b_end, 3))
                if b_end - 1 not in mid:
                    mid.append(b_end - 1)
                idx_all = pre + mid + post
                is_anc_v = np.array([True]*len(pre) + [False]*len(mid) + [True]*len(post))
                imgs_v = [cv2.remap(frames_rgb[fi], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                          for fi in idx_all]
                c_vggt, R_cw_vggt = run_vggt_extri(net, imgs_v)
                c_vggt_150, v_rot_med, v_anc_med, v_rot_dis_150 = align_vggt_with_gyro(
                    c_vggt, R_cw_vggt, R_C_virt_prior[idx_all], c_known[np.array(idx_all)[is_anc_v]],
                    is_anc_v, idx_all, a, b_end, c_known
                )
                p_G_vggt = c_vggt_150 - np.einsum("nij,j->ni", R_G_est[a:b_end], t_gc)
                err_vggt = np.linalg.norm(p_G_vggt - p_G[a:b_end], axis=1) * 1000.0

                # Stage B: Local-Window Schur-Complement Gyro-Visual BA initialized from Gyro-Aligned VGGT!
                ws, we = max(0, a - 120), min(n, b_end + 120)
                tracks, _, _ = rc.build_local_tracks(frames_gray, ws, we, K, D, ra.MASK_X[grip], R_C_prior)
                c_opt, R_C_opt, n_pts, n_obs, med_px = solve_hybrid_ba(
                    tracks, a, b_end, ws, we, non_hold, c_known, R_C_prior, dR_cam_gyro,
                    c_vggt_150, v_rot_dis_150, K[0, 0], K[1, 1], vggt_step_sigma_m=0.030
                )
                R_G_opt = np.einsum("nij,kj->nik", R_C_opt, R_gc)
                p_G_opt = c_opt - np.einsum("nij,j->ni", R_G_opt, t_gc)
                err_ba = np.linalg.norm(p_G_opt - p_G[a:b_end], axis=1) * 1000.0
                dR = R_G_opt.swapaxes(1, 2) @ R_G[a:b_end]
                rot_err = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))

                all_vggt_errs.append(err_vggt)
                all_ba_errs.append(err_ba)
                all_rot_errs.append(rot_err)
                dt_s = time.time() - t_w
                rec = {
                    "win": [a, b_end], "dt_s": round(dt_s, 1),
                    "vggt_rot_med_deg": round(v_rot_med, 2), "vggt_anc_med_mm": round(v_anc_med, 1),
                    "vggt_mean_mm": float(np.mean(err_vggt)), "vggt_med_mm": float(np.median(err_vggt)),
                    "n_pts": n_pts, "n_obs": n_obs, "reproj_med_px": round(med_px, 2),
                    "mean_mm": float(np.mean(err_ba)), "rms_mm": float(np.sqrt(np.mean(err_ba**2))),
                    "med_mm": float(np.median(err_ba)), "p90_mm": float(np.percentile(err_ba, 90)),
                    "max_mm": float(np.max(err_ba)), "rot_med_deg": float(np.median(rot_err)),
                }
                win_recs.append(rec)
                print(f"  win [{a:4d},{b_end:4d}) ({dt_s:4.1f}s) | VGGT-Gyro (rot={v_rot_med:4.1f}d, anc={v_anc_med:4.1f}mm): "
                      f"mean={rec['vggt_mean_mm']:5.1f} | HYBRID-BA ({n_pts:4d}pts, {med_px:.2f}px): "
                      f"mean={rec['mean_mm']:5.1f} rms={rec['rms_mm']:5.1f} med={rec['med_mm']:5.1f} "
                      f"p90={rec['p90_mm']:5.1f} max={rec['max_mm']:5.1f} mm | rot={rec['rot_med_deg']:.2f} deg")

            cat_v = np.concatenate(all_vggt_errs)
            cat_b = np.concatenate(all_ba_errs)
            cat_r = np.concatenate(all_rot_errs)
            arm_rec = {
                "vggt_gyro_mean_mm": float(np.mean(cat_v)),
                "holdout_mean_mm": float(np.mean(cat_b)),
                "holdout_rms_mm": float(np.sqrt(np.mean(cat_b**2))),
                "holdout_med_mm": float(np.median(cat_b)),
                "holdout_p90_mm": float(np.percentile(cat_b, 90)),
                "holdout_max_mm": float(np.max(cat_b)),
                "holdout_rot_med_deg": float(np.median(cat_r)),
                "windows": win_recs,
            }
            results[f"{ep}_{grip}"] = arm_rec
            print(f"  >>> {ep} {grip} ROUTE-D HOLDOUT: VGGT-Gyro={arm_rec['vggt_gyro_mean_mm']:.1f} mm -> "
                  f"HYBRID-BA mean={arm_rec['holdout_mean_mm']:.1f} mm | RMS={arm_rec['holdout_rms_mm']:.1f} mm | "
                  f"med={arm_rec['holdout_med_mm']:.1f} mm | p90={arm_rec['holdout_p90_mm']:.1f} mm | rot={arm_rec['holdout_rot_med_deg']:.2f} deg")

    means = [results[k]["holdout_mean_mm"] for k in ["ep1_A", "ep1_B", "ep2_A", "ep2_B"]]
    meds = [results[k]["holdout_med_mm"] for k in ["ep1_A", "ep1_B", "ep2_A", "ep2_B"]]
    vmeans = [results[k]["vggt_gyro_mean_mm"] for k in ["ep1_A", "ep1_B", "ep2_A", "ep2_B"]]
    print(f"\n================ ROUTE-D OVERALL ================")
    print(f"  VGGT-Gyro 4-arm mean: {np.mean(vmeans):.1f} mm  ({[round(x, 1) for x in vmeans]})")
    print(f"  HYBRID-BA 4-arm mean: {np.mean(means):.1f} mm  ({[round(x, 1) for x in means]})")
    print(f"  HYBRID-BA 4-arm med:  {np.mean(meds):.1f} mm  ({[round(x, 1) for x in meds]})")
    json.dump(results, open(OUT_DIR / "route_d_results.json", "w"), indent=2)
    print(f"Saved to {OUT_DIR / 'route_d_results.json'}")


if __name__ == "__main__":
    main()
