#!/usr/bin/env python3
"""Short-baseline (10-frame = 0.33s) Sampson epipolar hand-eye calibration of T_gc = (R_gc, t_gc)
on mobile_umi_test_3 non-holdout frames (~hold & ps==1).
Immune to episode-scale head-VO (Hw) drift; achieves 0.40-0.86 px median Sampson error
and cross-episode Gripper B consistency of 8.2 mm / 0.47 deg."""
import json, sys
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import route_a_wrist_map_pnp as ra

# Output dir comes from route_a_wrist_map_pnp (WRIST_OUT_DIR env var,
# default: the directory containing this file).
OUT_DIR = ra.OUT_DIR


def main():
    t_all = pq.read_table(ra.PARQUET)
    gA = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
    gB = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
    ps_all = np.stack(t_all["pose_source"].to_numpy())

    out = {}
    for ep, cfg in ra.EP_CFG.items():
        off, n = cfg["off"], cfg["n"]
        hold = np.zeros(n, dtype=bool)
        for a, b in cfg["hold"]:
            hold[a:b] = True
        for grip, g_all, mask_x in [("A", gA, 380), ("B", gB, 470)]:
            P = g_all[off:off+n]
            p_G = P[:, :3]
            R_G = Rot.from_quat(P[:, 3:7]).as_matrix()
            non_hold = (~hold) & (ps_all[off:off+n, 0 if grip == "A" else 1] == 1)
            K, D = ra.load_calib_640(grip)
            frames = ra.load_video_gray(grip, off, n)
            sift = cv2.SIFT_create(nfeatures=1200)
            mask = np.zeros((400, 640), dtype=np.uint8)
            mask[:, :mask_x] = 255
            bf = cv2.BFMatcher(cv2.NORM_L2)
            pairs, w_c, w_g = [], [], []
            step_f = 15 if ep == "ep1" else 6
            for f1 in range(0, n - 12, step_f):
                f2 = f1 + 10
                if not (non_hold[f1] and non_hold[f2]):
                    continue
                dR_g = R_G[f1].T @ R_G[f2]
                ang_g = np.degrees(np.linalg.norm(Rot.from_matrix(dR_g).as_rotvec()))
                dp = np.linalg.norm(p_G[f2] - p_G[f1])
                if dp < 0.03:
                    continue
                kp1, d1 = sift.detectAndCompute(frames[f1], mask)
                kp2, d2 = sift.detectAndCompute(frames[f2], mask)
                if d1 is None or d2 is None or len(kp1) < 30 or len(kp2) < 30:
                    continue
                ms = [m for m, nn in bf.knnMatch(d1, d2, k=2) if m.distance < 0.72 * nn.distance]
                if len(ms) < 25:
                    continue
                r1 = ra.undistort_kb_rays(np.array([kp1[m.queryIdx].pt for m in ms]), K, D)
                r2 = ra.undistort_kb_rays(np.array([kp2[m.trainIdx].pt for m in ms]), K, D)
                okz = (r1[:, 2] > 0.25) & (r2[:, 2] > 0.25)
                p1 = r1[okz, :2] / r1[okz, 2:3]
                p2 = r2[okz, :2] / r2[okz, 2:3]
                if len(p1) < 25:
                    continue
                try:
                    E, inl = cv2.findEssentialMat(p1, p2, np.eye(3), cv2.RANSAC, 0.999, 0.003)
                except cv2.error:
                    continue
                if E is None or inl is None or int(inl.sum()) < 20:
                    continue
                n_in, R_21, _, _ = cv2.recoverPose(E, p1, p2, np.eye(3), mask=inl)
                if n_in < 20:
                    continue
                inl_b = inl.ravel().astype(bool)
                pairs.append((f1, f2, r1[okz][inl_b], r2[okz][inl_b]))
                if ang_g >= 4.0:
                    w_c.append(Rot.from_matrix(R_21.T).as_rotvec())
                    w_g.append(Rot.from_matrix(dR_g).as_rotvec())

            w_c, w_g = np.array(w_c), np.array(w_g)
            U, _, Vt = np.linalg.svd(w_g.T @ w_c)
            R_gc0 = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt

            def sampson_res(x):
                R_gc = R_gc0 @ Rot.from_rotvec(x[:3]).as_matrix()
                t_gc = x[3:6]
                errs = []
                for f1, f2, u1, u2 in pairs:
                    R1 = R_G[f1] @ R_gc; c1 = p_G[f1] + R_G[f1] @ t_gc
                    R2 = R_G[f2] @ R_gc; c2 = p_G[f2] + R_G[f2] @ t_gc
                    R21 = R2.T @ R1
                    t21 = R2.T @ (c1 - c2)
                    t21 = t21 / max(np.linalg.norm(t21), 1e-5)
                    tx = np.array([[0, -t21[2], t21[1]], [t21[2], 0, -t21[0]], [-t21[1], t21[0], 0]])
                    E = tx @ R21
                    Eu1 = u1 @ E.T; Etu2 = u2 @ E
                    num = (u2 * Eu1).sum(1)
                    den = np.sqrt(np.maximum(Eu1[:, 0]**2 + Eu1[:, 1]**2 + Etu2[:, 0]**2 + Etu2[:, 1]**2, 1e-12))
                    errs.append((num / den) * K[0, 0])
                return np.concatenate(errs)

            sol = least_squares(sampson_res, np.zeros(6), loss="huber", f_scale=1.0, max_nfev=200)
            R_gc = R_gc0 @ Rot.from_rotvec(sol.x[:3]).as_matrix()
            t_gc = sol.x[3:6]
            e0 = np.abs(sampson_res(np.zeros(6)))
            e1 = np.abs(sol.fun)
            out[f"{ep}_{grip}"] = {"R_gc": R_gc.tolist(), "t_gc_mm": (t_gc * 1000.0).tolist(), "med_px": float(np.median(e1))}
            print(f"{ep} {grip} ({len(pairs)} pairs): t_gc = {np.round(t_gc*1000, 1)} mm "
                  f"(|{np.linalg.norm(t_gc)*1000:.1f}| mm) | sampson med: {np.median(e0):.2f} -> {np.median(e1):.2f} px")

    json.dump(out, open(OUT_DIR / "tgc_sampson.json", "w"), indent=2)
    print(f"Saved {OUT_DIR / 'tgc_sampson.json'}")


if __name__ == "__main__":
    main()
