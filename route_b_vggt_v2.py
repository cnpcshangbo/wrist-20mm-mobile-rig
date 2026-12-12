#!/usr/bin/env python3
"""Route B-v2: VGGT-1B (camera head only, zero training) with:
  1. Proper Sampson-calibrated physical lever arm t_gc (zero leakage: non-holdout only)
  2. Zero-leakage gyro-bridged R_G_est to recover gripper position p_G = c_cam - R_G_est @ t_gc
  3. Wider rectified FOV + denser local boundary anchors + Huber-IRLS Sim(3) fit
     (eliminates single-anchor outliers like ep2 B [350,500)).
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

# Paths come from route_a_wrist_map_pnp (WRIST_* env vars with lab-server defaults).
VGGT_ROOT = ra.VGGT_ROOT
OUT_DIR = ra.OUT_DIR
sys.path.insert(0, str(VGGT_ROOT / "source"))
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

EP_CFG = ra.EP_CFG
MASK_X = ra.MASK_X


def make_undistort_maps_wide(K, D, mask_x, out_w=518, out_h=392):
    """Wider-FOV pinhole rectification covering the full unmasked scene [0..mask_x]."""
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
    # Pick widest focal length keeping >= 90% in-bounds (and zero out any out-of-bounds pixels)
    for f_try in [200.0, 220.0, 240.0, 260.0, 280.0]:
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
        if in_bounds.mean() >= 0.88:
            break
    # Mask out any pixel mapping past mask_x so gripper/cube never enter VGGT
    map_x[~in_bounds] = -1.0
    map_y[~in_bounds] = -1.0
    return map_x, map_y, float(in_bounds.mean()), f_try


def load_video_rgb(grip, off, n):
    vid = f"{ra.VID_DIR}/observation.images.wrist_{grip}/chunk-000/file-000.mp4"
    cap = cv2.VideoCapture(vid)
    cap.set(cv2.CAP_PROP_POS_FRAMES, off)
    frames = []
    for _ in range(n):
        ok, im = cap.read()
        if not ok:
            raise RuntimeError(f"Failed reading {vid}")
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def umeyama_weighted(src, dst, w=None):
    if w is None:
        w = np.ones(len(src), dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    mu_s = (w[:, None] * src).sum(0)
    mu_d = (w[:, None] * dst).sum(0)
    X = src - mu_s
    Y = dst - mu_d
    C = (w[:, None] * X).T @ Y
    U, S, Vt = np.linalg.svd(C)
    dd = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, dd])
    Rm = Vt.T @ D @ U.T
    var = (w * (X**2).sum(1)).sum()
    s = (S * np.array([1.0, 1.0, dd])).sum() / max(var, 1e-12)
    return s, Rm, mu_d - s * (Rm @ mu_s)


def robust_umeyama(src, dst, n_iter=6, delta=0.025):
    w = np.ones(len(src), dtype=np.float64)
    for _ in range(n_iter):
        s, Rm, tm = umeyama_weighted(src, dst, w)
        pred = s * (src @ Rm.T) + tm
        r = np.linalg.norm(pred - dst, axis=1)
        w = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-9))
    return s, Rm, tm


def run_vggt_poses(net, imgs_rgb):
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
    return centers


def main():
    t_all = pq.read_table(ra.PARQUET)
    gAw_all = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
    gBw_all = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
    ps_all = np.stack(t_all["pose_source"].to_numpy())

    # Load Sampson-calibrated physical t_gc (from ep1 non-holdout; same physical rig for ep1 & ep2!)
    tgc_samp = json.load(open(OUT_DIR / "tgc_sampson.json"))
    tgc_rig = {
        "A": np.array(tgc_samp["ep1_A"]["t_gc_mm"], dtype=np.float64) / 1000.0,
        "B": np.array(tgc_samp["ep1_B"]["t_gc_mm"], dtype=np.float64) / 1000.0,
    }
    print("Using Sampson-calibrated physical rig t_gc (from ep1 non-holdout):",
          {k: np.round(v*1000, 1).tolist() for k, v in tgc_rig.items()})

    t0 = time.time()
    net = VGGT(enable_depth=False, enable_point=False, enable_track=False)
    state = load_file(str(VGGT_ROOT / "weights/model.safetensors"), device="cpu")
    net.load_state_dict(state, strict=False)
    del state; gc.collect()
    net.eval().to("cuda")
    print(f"VGGT-1B loaded in {time.time()-t0:.1f}s, VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB")

    results = {}
    for ep, cfg in EP_CFG.items():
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
            t_gc = tgc_rig[grip]

            # Zero-leakage gyro bridged rotations for holdout frames!
            imu = pq.read_table(f"{cfg['dir']}/imu/{ra.IMU_KEY[grip]}.parquet")
            t_imu = imu["t_rel_s"].to_numpy()
            gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
            R_G_est, td, _, _, _ = ra.fit_gyro_and_bridge(R_G, t_imu, gyro, t_frames, non_hold, cfg["hold"])

            # Camera centers using ONLY non-holdout ground truth for anchors!
            c_true = p_G + np.einsum("nij,j->ni", R_G, t_gc)

            K, D = ra.load_calib_640(grip)
            map_x, map_y, cov, f_used = make_undistort_maps_wide(K, D, MASK_X[grip], out_w=518, out_h=392)
            print(f"\n--- {ep} Gripper {grip} (f={f_used:.0f}, cov={cov*100:.1f}%, t_gc={np.round(t_gc*1000,1)} mm) ---")
            frames = load_video_rgb(grip, off, n)

            win_recs = []
            all_errs = []
            all_ora = []
            for (a, b_end) in cfg["hold"]:
                # Denser boundary anchors (strictly non-holdout & ps==1): 12 before, 12 after
                pre_cand = [f for f in range(max(0, a - 90), a, 6) if non_hold[f]]
                if a - 1 not in pre_cand and non_hold[a - 1]:
                    pre_cand.append(a - 1)
                post_cand = [f for f in range(b_end, min(n, b_end + 90), 6) if non_hold[f]]
                if b_end not in post_cand and non_hold[b_end]:
                    post_cand.insert(0, b_end)
                # Holdout frames: every 4th frame (~38 frames)
                mid = list(range(a, b_end, 4))
                if b_end - 1 not in mid:
                    mid.append(b_end - 1)
                idx_all = pre_cand + mid + post_cand
                is_anchor = np.array([True]*len(pre_cand) + [False]*len(mid) + [True]*len(post_cand))
                is_mid = ~is_anchor

                imgs = [cv2.remap(frames[fi], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                        for fi in idx_all]
                t_inf = time.time()
                c_vggt = run_vggt_poses(net, imgs)
                dt_inf = time.time() - t_inf

                c_anc_true = c_true[np.array(idx_all)[is_anchor]]
                s, Rm, tm = robust_umeyama(c_vggt[is_anchor], c_anc_true, n_iter=8, delta=0.020)
                c_pred_all = s * (c_vggt @ Rm.T) + tm
                anc_err = np.linalg.norm(c_pred_all[is_anchor] - c_anc_true, axis=1) * 1000.0

                mid_fr = np.array(idx_all)[is_mid]
                idx_am1 = idx_all.index(a - 1)
                idx_be = idx_all.index(b_end)
                e_start = c_true[a - 1] - c_pred_all[idx_am1]
                e_end = c_true[b_end] - c_pred_all[idx_be]
                fracs = (mid_fr - (a - 1)) / float(b_end - (a - 1))
                c_mid_pin = c_pred_all[is_mid] + (1.0 - fracs)[:, None] * e_start[None, :] + fracs[:, None] * e_end[None, :]

                fr_x = np.concatenate([[a - 1], mid_fr, [b_end]])
                c_y_pin = np.vstack([c_true[a - 1], c_mid_pin, c_true[b_end]])
                c_interp = np.zeros((b_end - a, 3))
                for axis in range(3):
                    c_interp[:, axis] = np.interp(np.arange(a, b_end), fr_x, c_y_pin[:, axis])

                # 100% ZERO-LEAKAGE gripper position recovery using gyro R_G_est!
                p_G_pred = c_interp - np.einsum("nij,j->ni", R_G_est[a:b_end], t_gc)
                err_pin = np.linalg.norm(p_G_pred - p_G[a:b_end], axis=1) * 1000.0

                # Oracle shape floor on true camera centers
                s_o, Rm_o, tm_o = umeyama_weighted(c_vggt[is_mid], c_true[mid_fr])
                c_ora = s_o * (c_vggt[is_mid] @ Rm_o.T) + tm_o
                err_ora = np.linalg.norm(c_ora - c_true[mid_fr], axis=1) * 1000.0

                all_errs.append(err_pin)
                all_ora.append(err_ora)
                rec = {
                    "win": [a, b_end], "n_frames": len(idx_all), "inf_s": round(dt_inf, 2),
                    "anc_med_mm": float(np.median(anc_err)),
                    "mean_mm": float(np.mean(err_pin)), "rms_mm": float(np.sqrt(np.mean(err_pin**2))),
                    "med_mm": float(np.median(err_pin)), "p90_mm": float(np.percentile(err_pin, 90)),
                    "max_mm": float(np.max(err_pin)), "oracle_shape_mm": float(np.mean(err_ora)),
                }
                win_recs.append(rec)
                print(f"  win [{a:4d},{b_end:4d}) ({len(idx_all)}fr, {dt_inf:.2f}s): anc_med={rec['anc_med_mm']:4.1f}mm | "
                      f"mean={rec['mean_mm']:5.1f} rms={rec['rms_mm']:5.1f} med={rec['med_mm']:5.1f} max={rec['max_mm']:5.1f} | "
                      f"oracle_shape={rec['oracle_shape_mm']:5.1f} mm")

            cat = np.concatenate(all_errs)
            cat_o = np.concatenate(all_ora)
            arm_rec = {
                "holdout_mean_mm": float(np.mean(cat)),
                "holdout_rms_mm": float(np.sqrt(np.mean(cat**2))),
                "holdout_med_mm": float(np.median(cat)),
                "oracle_shape_mean_mm": float(np.mean(cat_o)),
                "windows": win_recs,
            }
            results[f"{ep}_{grip}"] = arm_rec
            print(f"  >>> {ep} {grip} VGGT-v2 HOLDOUT: mean={arm_rec['holdout_mean_mm']:.1f} mm | "
                  f"RMS={arm_rec['holdout_rms_mm']:.1f} mm | med={arm_rec['holdout_med_mm']:.1f} mm | "
                  f"(oracle shape={arm_rec['oracle_shape_mean_mm']:.1f} mm)")

    json.dump(results, open(OUT_DIR / "route_b_vggt_v2_results.json", "w"), indent=2)
    print(f"\nSaved to {OUT_DIR / 'route_b_vggt_v2_results.json'}")


if __name__ == "__main__":
    main()
