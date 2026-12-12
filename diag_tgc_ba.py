#!/usr/bin/env python3
"""Diagnose why T_gc BA stopped at t_gc ~ 0 and reproj ~ 6.5 px:
Test (1) proper convergence via Schur/alternating BA,
(2) mono_1 vs mono_2 intrinsics swap check,
(3) true physical t_gc cross-episode consistency!"""
import json, time
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import route_a_wrist_map_pnp as ra

def load_calib_640_by_key(cam_key):
    c = json.load(open(f"{ra.SAMPLES}/mumi_mobile_umi_test_3_ep1/calibration/in_take_charuco/calibration.json"))
    fe = c["intrinsics"][cam_key]["fisheye"]
    K = np.array(fe["K"], dtype=np.float64)
    K[:2, :] /= 3.0
    D = np.array(fe["D"], dtype=np.float64)
    return K, D

def solve_tgc_ba_clean(frames, non_hold_idx, p_G, R_G, K, D, mask_x, stride=5):
    kf_idx = non_hold_idx[::stride]
    R_gc_init, feats = ra.estimate_Rgc_initial(frames, kf_idx, R_G, K, D, mask_x)
    kf_valid = [fi for fi in kf_idx if fi in feats]
    bf = cv2.BFMatcher(cv2.NORM_L2)
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    def union(a, b):
        ra_, rb_ = find(a), find(b)
        if ra_ != rb_:
            parent[rb_] = ra_
    pos_kf = np.array([p_G[fi] for fi in kf_valid])
    R_kf = np.array([R_G[fi] for fi in kf_valid])
    pair_set = set()
    nk = len(kf_valid)
    for i in range(nk):
        for s in (1, 2, 4, 8):
            if i + s < nk:
                pair_set.add((i, i + s))
        dists = np.linalg.norm(pos_kf - pos_kf[i], axis=1)
        dR = R_kf[i].T @ R_kf
        angs = np.degrees(np.arccos(np.clip((dR[:,0,0]+dR[:,1,1]+dR[:,2,2]-1)*0.5, -1, 1)))
        order = np.argsort(dists + 0.005 * angs)
        added = 0
        for j in order:
            if abs(j - i) >= 10 and dists[j] < 0.25 and angs[j] < 35.0:
                pair_set.add((min(i, j), max(i, j)))
                added += 1
                if added >= 4:
                    break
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
        for m, ok in zip(good, inl.ravel().astype(bool)):
            if ok:
                union((f1, m.queryIdx), (f2, m.trainIdx))
    tracks_raw = {}
    for node in list(parent.keys()):
        tracks_raw.setdefault(find(node), []).append(node)

    # First collect tracks with >= 4 views and parallax >= 5 deg (don't aggressively filter by t_gc=0 reproj!)
    tracks = []
    for nodes in tracks_raw.values():
        by_f = {}
        for fi, ki in nodes:
            if fi not in by_f:
                by_f[fi] = ki
        if len(by_f) < 4:
            continue
        obs = sorted(by_f.items())
        dirs = [R_G[fi] @ R_gc_init @ feats[fi][1][ki] for fi, ki in obs]
        D_arr = np.array(dirs)
        max_ang = np.degrees(np.arccos(np.clip((D_arr @ D_arr.T).min(), -1, 1)))
        if max_ang < 6.0:
            continue
        tracks.append(obs)
    tracks.sort(key=lambda tr: -len(tr))
    cal_tracks = tracks[:min(300, len(tracks))]

    # Variable projection: given 6-DoF (dR, t_gc), triangulate each track in closed form, compute pixel reproj!
    # That's a 6-parameter nonlinear least squares problem!! No 1800-variable local minima!
    obs_by_tr = []
    for tr in cal_tracks:
        fis = np.array([fi for fi, _ in tr])
        rays = np.array([feats[fi][1][ki] for fi, ki in tr])
        uvs = np.array([feats[fi][0][ki] for fi, ki in tr])
        obs_by_tr.append((fis, R_G[fis], p_G[fis], rays, uvs))

    def eval_6dof(x):
        R_gc = R_gc_init @ Rot.from_rotvec(x[:3]).as_matrix()
        t_gc = x[3:6]
        res_all = []
        for fis, Rg, pg, rays, uvs in obs_by_tr:
            # Centers: c_i = pg_i + Rg_i @ t_gc
            centers = pg + np.einsum("nij,j->ni", Rg, t_gc)
            # World dirs: d_i = Rg_i @ R_gc @ ray_i
            dirs = np.einsum("nij,jk,nk->ni", Rg, R_gc, rays)
            # Linear triangulation: (sum (I - d d^T)) X = sum (I - d d^T) c
            I = np.eye(3)
            P = I[None, :, :] - dirs[:, :, None] * dirs[:, None, :]
            A = P.sum(axis=0)
            b = np.einsum("nij,nj->i", P, centers)
            try:
                X = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                res_all.append(np.full(len(fis) * 2, 50.0))
                continue
            in_g = np.einsum("nji,nj->ni", Rg, X[None, :] - pg) - t_gc[None, :]
            Xc = in_g @ R_gc
            bad = Xc[:, 2] < 0.08
            Xc[:, 2] = np.maximum(Xc[:, 2], 0.08)
            uv = ra.project_kb(Xc, K, D)
            err = uv - uvs
            err[bad] = 50.0
            res_all.append(err.ravel())
        return np.concatenate(res_all)

    t0 = time.time()
    sol = least_squares(eval_6dof, np.zeros(6), loss="huber", f_scale=2.0, max_nfev=100)
    R_gc_opt = R_gc_init @ Rot.from_rotvec(sol.x[:3]).as_matrix()
    t_gc_opt = sol.x[3:6]
    err_px = np.linalg.norm(sol.fun.reshape(-1, 2), axis=1)
    # Also do 1 round of outlier track rejection and refit!
    keep_tr = []
    idx = 0
    for tr_data in obs_by_tr:
        m = len(tr_data[0])
        e_tr = err_px[idx:idx+m]
        idx += m
        if np.median(e_tr) < 5.0:
            keep_tr.append(tr_data)
    obs_by_tr = keep_tr
    sol2 = least_squares(eval_6dof, sol.x, loss="huber", f_scale=1.5, max_nfev=100)
    R_gc_opt = R_gc_init @ Rot.from_rotvec(sol2.x[:3]).as_matrix()
    t_gc_opt = sol2.x[3:6]
    err_px2 = np.linalg.norm(sol2.fun.reshape(-1, 2), axis=1)
    print(f"    VarProj 6-DoF ({time.time()-t0:.1f}s, {len(obs_by_tr)}/{len(cal_tracks)} tracks): "
          f"t_gc = {np.round(t_gc_opt*1000, 1)} mm (|{np.linalg.norm(t_gc_opt)*1000:.1f}| mm), "
          f"dR = {np.degrees(np.linalg.norm(sol2.x[:3])):.2f} deg, "
          f"reproj med = {np.median(err_px2):.2f} px, p90 = {np.percentile(err_px2, 90):.2f} px")
    return R_gc_opt, t_gc_opt, float(np.median(err_px2))

t_all = pq.read_table(ra.PARQUET)
gAw_all = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
gBw_all = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
ps_all = np.stack(t_all["pose_source"].to_numpy())

out = {}
for ep, cfg in ra.EP_CFG.items():
    off, n = cfg["off"], cfg["n"]
    hold = np.zeros(n, dtype=bool)
    for a, b in cfg["hold"]:
        hold[a:b] = True
    for grip, g_all in [("A", gAw_all), ("B", gBw_all)]:
        P = g_all[off:off+n]
        p_G = P[:, :3]
        R_G = Rot.from_quat(P[:, 3:7]).as_matrix()
        ps = ps_all[off:off+n, 0 if grip == "A" else 1] == 1
        non_hold_idx = np.where((~hold) & ps)[0]
        frames = ra.load_video_gray(grip, off, n)
        stride = 8 if ep == "ep1" else 3
        print(f"\n=== {ep} Gripper {grip} ===")
        for cam_key in [ra.CAM_KEY[grip], "mono_1" if ra.CAM_KEY[grip] == "mono_2" else "mono_2"]:
            K, D = load_calib_640_by_key(cam_key)
            tag = "ASSIGNED" if cam_key == ra.CAM_KEY[grip] else "SWAPPED"
            print(f"  [{tag}: {cam_key}] cx={K[0,2]:.1f}, cy={K[1,2]:.1f}")
            R_gc, t_gc, med_px = solve_tgc_ba_clean(frames, non_hold_idx, p_G, R_G, K, D, ra.MASK_X[grip], stride=stride)
            out[f"{ep}_{grip}_{tag}"] = {"cam": cam_key, "t_gc_mm": (t_gc*1000).tolist(), "med_px": med_px, "R_gc": R_gc.tolist()}

print("\n=== CROSS-EPISODE CONSISTENCY ===")
for tag in ["ASSIGNED", "SWAPPED"]:
    for grip in ["A", "B"]:
        t1 = np.array(out[f"ep1_{grip}_{tag}"]["t_gc_mm"])
        t2 = np.array(out[f"ep2_{grip}_{tag}"]["t_gc_mm"])
        R1 = np.array(out[f"ep1_{grip}_{tag}"]["R_gc"])
        R2 = np.array(out[f"ep2_{grip}_{tag}"]["R_gc"])
        dR = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1)*0.5, -1, 1)))
        print(f"  {tag:8s} Gripper {grip}: ep1={np.round(t1,1)} vs ep2={np.round(t2,1)} mm | |dt|={np.linalg.norm(t1-t2):.1f} mm | dR={dR:.2f} deg | med_px={out[f'ep1_{grip}_{tag}']['med_px']:.2f}/{out[f'ep2_{grip}_{tag}']['med_px']:.2f}")
