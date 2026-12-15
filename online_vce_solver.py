#!/usr/bin/env python3
"""Unified Online-VCE Adaptive Visual-Inertial Schur BA Solver.

Turns the accelerometer weight w_acc from a tuned constant into an online-estimated
quantity inside the Schur-complement bundle adjustment via Förstner / MacKay
Variance Component Estimation (VCE) with DC gravity-leakage bias-variance MSE:

    r_eff_acc   = 3*L - tr(A_red^{-1} N_acc)
    sigma_a_mse = sqrt( SSE_acc / r_eff_acc + dg_coeff * ||delta_g_excess||^2 )
    sigma_vis   = gamma_vis * sqrt(N_obs / N_pts) * sigma_vis_px
    w_acc       = clip( sigma_vis / (sigma_a_mse * dt^2), w_min, w_max )

Strictly zero leakage: uses only non-holdout flanks [ws, we) for initial w_0 and
reference local gravity g_w_loc, plus the window's own BA residuals and normal matrices.
"""
import os
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

# Path configuration (generalized for the public repo, 2026-12-15; same
# pattern as val_common.py / route_f_tdcam_final.py). Defaults assume all
# route_*.py / arm modules sit in one directory (repo layout) and results
# land next to the scripts. On the lab server the original runs used
# WRIST_WORK_DIR=~/starpilot with per-arm scratch dirs for WRIST_OUT_DIR,
# WRIST_ORCA_DIR, WRIST_REF_PICKLE_DIR, WRIST_ARM_A_DIR, WRIST_ARM_C_DIR.
SCRIPT_DIR = Path(__file__).resolve().parent
WORK = Path(os.environ.get("WRIST_WORK_DIR", SCRIPT_DIR))
ORCA = Path(os.environ.get("WRIST_ORCA_DIR", SCRIPT_DIR))  # tgc_sampson.json lives here
OUT = Path(os.environ.get("WRIST_OUT_DIR", SCRIPT_DIR))    # result pickles / JSONs land here
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ORCA))

import route_a_wrist_map_pnp as ra
import route_c_local_gyro_ba as rc
import route_e_spherical_viba as re1
import route_e_v2 as re2


def compute_flank_noise_and_gravity(p_anc, R_anc, a_bar_g, B_bar_g, clip, sgn, b_a, g_w, t_gi, dt, non_hold, ws, we):
    """Estimate local non-holdout flank gravity g_w_loc and trimmed flank accel RMS strictly on non-holdout flanks."""
    import route_f_precision_viba as rf
    n = len(p_anc)
    gw_loc = rf.fit_local_flank_gravity(p_anc, R_anc, a_bar_g, B_bar_g, sgn, b_a, t_gi, dt, non_hold, clip, ws, we)
    if gw_loc is None:
        gw_loc = g_w.copy()
    idx = np.arange(max(1, ws + 1), min(n - 1, we - 1))
    ok = non_hold[idx] & non_hold[idx - 1] & non_hold[idx + 1] & (~clip[idx])
    idx = idx[ok]
    if len(idx) < 10:
        return gw_loc, 0.7
    dt2 = dt * dt
    a_gt = (p_anc[idx + 1] - 2.0 * p_anc[idx] + p_anc[idx - 1]) / dt2
    ddR = (R_anc[idx + 1] - 2.0 * R_anc[idx] + R_anc[idx - 1]) / dt2
    a_pred = (
        sgn * np.einsum("nij,nj->ni", R_anc[idx], a_bar_g[idx])
        - np.einsum("nij,njk,k->ni", R_anc[idx], B_bar_g[idx], b_a)
        + gw_loc[None, :]
        - np.einsum("nij,j->ni", ddR, t_gi)
    )
    en = np.linalg.norm(a_gt - a_pred, axis=1)
    inl = en < 3.0
    flank_rms = float(np.sqrt(np.mean(en[inl] ** 2))) if inl.any() else 0.7
    return gw_loc, flank_rms


def solve_online_vce(
    tracks, a, b_end, win_start, win_end, is_anchor, c_known, R_C_prior, dR_cam_gyro,
    a_bar_g, B_bar_g, R_gc, sgn, b_a, g_w_ep, gw_loc, l_ic, dt, K, D,
    c_init_150, flank_rms_loc,
    c_vggt_150=None, vggt_rot_dis_150=None, vggt_step_sigma_m=0.0,
    proj_mode="pinhole", huber_acc_mps2=2.0,
    use_rot_grav_jac=True, use_delta_bg=True, cauchy_scale=1.0,
    progressive_stage0=True, w_dg_sigma=1.0,
    # Online VCE parameters:
    gamma_vis=1.5,
    dg_coeff=1.0,
    combine_dof36="geo",  # "dof6" (use w_dof6), "geo" (sqrt(w_dof3 * w_dof6)), "min" (min(w_dof3, w_dof6))
    w_min=500.0,
    w_max=25000.0,
    fixed_post_init_w=None,  # for ablation: if set, uses fixed weight after Stage 0-1 safe init
):
    """Single-pipeline online Förstner VCE Schur-complement VI-BA.
    Stages:
      0 (optional CPU): dof=3 coarse triangulation (max_px=45, cauchy=7.0) at safe flank w_0
      1:                dof=3 mid triangulation    (max_px=12, cauchy=2.5) at safe flank w_0 -> VCE update w_1
      2:                dof=3 fine triangulation   (max_px=5.5, cauchy=1.8) at w_1 -> VCE update w_2 (dof=3)
      3a:               dof=6 full VI-BA           (max_px=4.0, cauchy=1.3) at w_2 -> VCE update w_3 (dof=6)
      3b:               dof=6 re-triangulated VI-BA(max_px=4.0, cauchy=1.3) at w_final = combine(w_2, w_3)
    """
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
    gw_ref = gw_loc if gw_loc is not None else g_w_ep

    sig_flank = flank_rms_loc if (np.isfinite(flank_rms_loc) and flank_rms_loc > 0.05) else 0.7
    w_init = float(np.clip(2.0 / (sig_flank * dt2), 1000.0, 5000.0))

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

    def add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dbg_cur, dof, w_acc_cur, w_vel=8.0, build_N_acc=False):
        a0 = a - win_start
        dg_off = L * dof
        dbg_off = L * dof + 3
        N_acc = np.zeros_like(H_aug) if build_N_acc else None
        acc_e_mps2 = np.zeros((L, 3), dtype=np.float64)
        acc_hubs = np.ones(L, dtype=np.float64)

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
            Rm_g = R_cur[li - 1] @ R_gc_T
            Rc_g = R_cur[li] @ R_gc_T
            Rp_g = R_cur[li + 1] @ R_gc_T
            v_a = sgn * a_bar_w[li] - B_bar_w[li] @ b_a
            lever_dd = (Rm_g - 2.0 * Rc_g + Rp_g) @ l_ic
            a_w = Rc_g @ v_a + g_w_ep + dg_cur
            r = (c_cur[li - 1] - 2.0 * c_cur[li] + c_cur[li + 1]) - lever_dd - a_w * dt2
            acc_e_mps2[t] = r / dt2

            rn = np.linalg.norm(r)
            hub = min(1.0, (huber_acc_mps2 * dt2) / max(rn, 1e-12)) if huber_acc_mps2 > 0 else 1.0
            acc_hubs[t] = hub
            wa2 = (w_acc_cur * w_acc_cur) * hub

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
                    blk = wa2 * (J1.T @ J2)
                    H_aug[s1:s1+3, s2:s2+3] += blk
                    if build_N_acc:
                        N_acc[s1:s1+3, s2:s2+3] += blk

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

        return N_acc, acc_e_mps2, acc_hubs

    def run_schur(c_cur, R_cur, dg_cur, dbg_cur, X, obs_cam, obs_pt, obs_xn, obs_yn, obs_uv,
                  dof, n_iter, cauchy_px, w_acc_cur, compute_vce=False):
        n_pts = len(X)
        if n_pts < 10:
            return c_cur, R_cur, dg_cur, dbg_cur, X, np.inf, None
        cam_fidx = free_idx[obs_cam]
        is_free_obs = cam_fidx >= 0
        lam = 1e-2
        n_c = L * dof
        n_extra = 6 if (dof == 6 and use_delta_bg) else 3
        c_px = cauchy_px * cauchy_scale

        for _ in range(n_iter):
            Rc_obs = R_cur[obs_cam]
            Xc = np.einsum("nji,nj->ni", Rc_obs, X[obs_pt] - c_cur[obs_cam])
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
            add_priors(H_aug, g_aug, c_cur, R_cur, dg_cur, dbg_cur, dof, w_acc_cur, build_N_acc=False)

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
        ex = fx * (Xc[:, 0] / z - obs_xn)
        ey = fy * (Xc[:, 1] / z - obs_yn)
        err_px = np.hypot(ex, ey)
        med_px = float(np.median(err_px))

        vce_info = None
        if compute_vce:
            Rc_obs = R_cur[obs_cam]
            inv_z = 1.0 / z; inv_z2 = inv_z * inv_z
            w = np.where(Xc[:, 2] > 0.12, 1.0 / (1.0 + (ex * ex + ey * ey) / (c_px * c_px)), 0.0)
            Jp = np.zeros((len(obs_cam), 2, 3), dtype=np.float64)
            Jp[:, 0, 0] = fx * inv_z; Jp[:, 0, 2] = -fx * Xc[:, 0] * inv_z2
            Jp[:, 1, 1] = fy * inv_z; Jp[:, 1, 2] = -fy * Xc[:, 1] * inv_z2
            J_X = np.einsum("mij,mkj->mik", Jp, Rc_obs)
            J_c = -J_X
            wJ_X = w[:, None, None] * J_X
            H_pp = np.zeros((n_pts, 3, 3), dtype=np.float64)
            np.add.at(H_pp, obs_pt, np.einsum("mij,mik->mjk", wJ_X, J_X))
            H_pp[:, 0, 0] += 1e-4; H_pp[:, 1, 1] += 1e-4; H_pp[:, 2, 2] += 1e-4
            H_pp_inv = np.linalg.inv(H_pp)
            f_mask = is_free_obs
            f_cam = cam_fidx[f_mask]; f_pt = obs_pt[f_mask]
            f_w = w[f_mask]; f_JX = J_X[f_mask]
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
            np.add.at(H_cc_diag, f_cam, np.einsum("mij,mik->mjk", wf_Jcam, f_Jcam))
            H_cp_obs = np.einsum("mij,mik->mjk", wf_Jcam, f_JX)
            H_cp_mat = np.zeros((n_c, n_pts * 3), dtype=np.float64)
            row_base = f_cam * dof; col_base = f_pt * 3
            for r_off in range(dof):
                for c_off in range(3):
                    np.add.at(H_cp_mat, (row_base + r_off, col_base + c_off), H_cp_obs[:, r_off, c_off])
            H_cp_3d = H_cp_mat.reshape(n_c, n_pts, 3)
            Y_3d = np.einsum("kni,nij->knj", H_cp_3d, H_pp_inv)
            S_mat = Y_3d.reshape(n_c, n_pts * 3) @ H_cp_mat.T
            H_vis_red = np.zeros((n_c + n_extra, n_c + n_extra), dtype=np.float64)
            for ci in range(L):
                H_vis_red[ci*dof:(ci+1)*dof, ci*dof:(ci+1)*dof] = H_cc_diag[ci]
            H_vis_red[:n_c, :n_c] -= S_mat

            H_aug = H_vis_red.copy()
            g_dummy = np.zeros(n_c + n_extra, dtype=np.float64)
            N_acc, acc_e_mps2, acc_hubs = add_priors(
                H_aug, g_dummy, c_cur, R_cur, dg_cur, dbg_cur, dof, w_acc_cur, build_N_acc=True
            )
            A_red = H_aug.copy()
            A_red[np.diag_indices_from(A_red)] += 1e-3
            tr_acc = float(np.trace(np.linalg.solve(A_red, N_acc)))
            tr_vis = float(np.trace(np.linalg.solve(A_red, H_vis_red)))
            r_eff_acc = max(3.0 * L - tr_acc, 3.0)
            sse_a = float(np.sum(acc_hubs[:, None] * (acc_e_mps2 ** 2)))
            sig_a_vce = float(np.sqrt(sse_a / r_eff_acc))

            in_vis = Xc[:, 2] > 0.12
            r2_v = ex[in_vis] ** 2 + ey[in_vis] ** 2
            vrms = float(np.sqrt(np.sum(w[in_vis] * r2_v) / max(2.0 * np.sum(in_vis) - 3.0 * n_pts - tr_vis, 1.0))) if in_vis.any() else 0.6
            if not np.isfinite(vrms) or vrms < 0.1:
                vrms = 0.6
            nbar = float(len(obs_cam)) / float(max(n_pts, 1))
            vis_eff = gamma_vis * np.sqrt(nbar) * vrms

            dg_ex = dg_cur + (g_w_ep - gw_ref)
            dg_ex_norm = float(np.linalg.norm(dg_ex))
            sig_a_mse = float(np.sqrt(max(sig_a_vce ** 2 + dg_coeff * (dg_ex_norm ** 2), 1e-6)))
            w_vce = float(np.clip(vis_eff / (sig_a_mse * dt2), w_min, w_max))
            vce_info = dict(
                dof=dof, r_eff_acc=r_eff_acc, sig_a_vce=sig_a_vce, dg_ex_norm=dg_ex_norm,
                sig_a_mse=sig_a_mse, vis_eff=vis_eff, vrms=vrms, nbar=nbar, w_vce=w_vce,
            )

        return c_cur, R_cur, dg_cur, dbg_cur, X, med_px, vce_info

    w_hist = [w_init]
    if progressive_stage0:
        X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=45.0, min_z=0.16, max_pts=1500)
        c, R_C, delta_g, delta_bg, X, _, _ = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, 3, 15, 7.0, w_init, False)

    X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=12.0, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, delta_bg, X, _, v1 = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, 3, 15, 2.5, w_init, compute_vce=(fixed_post_init_w is None))
    w_1 = fixed_post_init_w if fixed_post_init_w is not None else (v1["w_vce"] if v1 is not None else w_init)
    w_hist.append(w_1)

    X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=5.5, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, delta_bg, X, _, v2 = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, 3, 15, 1.8, w_1, compute_vce=(fixed_post_init_w is None))
    w_2 = fixed_post_init_w if fixed_post_init_w is not None else (v2["w_vce"] if v2 is not None else w_1)
    w_hist.append(w_2)

    X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=4.0, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, delta_bg, X, med_px, v3 = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, 6, 20, 1.3, w_2, compute_vce=(fixed_post_init_w is None))
    w_3 = fixed_post_init_w if fixed_post_init_w is not None else (v3["w_vce"] if v3 is not None else w_2)
    w_hist.append(w_3)

    if fixed_post_init_w is not None:
        w_final = fixed_post_init_w
    elif combine_dof36 == "geo":
        w_final = float(np.clip(np.sqrt(w_2 * w_3), w_min, w_max))
    elif combine_dof36 == "min":
        w_final = float(np.clip(min(w_2, w_3), w_min, w_max))
    else:
        w_final = w_3
    w_hist.append(w_final)

    # Final 6-DoF refinement pass with converged online VCE weight & updated triangulation
    X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init=4.0, min_z=0.16, max_pts=1500)
    c, R_C, delta_g, delta_bg, X, med_px, v4 = run_schur(c, R_C, delta_g, delta_bg, X, oc, op, ox, oy, ouv, 6, 20, 1.3, w_final, compute_vce=True)

    a0 = a - win_start
    diag = dict(
        w_hist=w_hist, w_final=w_final,
        v1=v1, v2=v2, v3=v3, v4=v4,
        dg_norm=float(np.linalg.norm(delta_g)),
        dbg_dps=float(np.degrees(np.linalg.norm(delta_bg))),
    )
    return c[a0:a0 + L], R_C[a0:a0 + L], len(X), len(oc), med_px, delta_g, delta_bg, diag
