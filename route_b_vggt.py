#!/usr/bin/env python3
"""Route B: Feed-forward dense 3D reconstruction (VGGT-1B, zero training, light inference)
on undistorted, scene-cropped wrist frames of mobile_umi_test_3 ep1 & ep2.

Tests two zero-leakage protocols:
  1. B-Bridge (Boundary-Anchored): Feed boundary non-holdout frames + holdout frames (every 5th frame)
     into VGGT-1B. Fit Sim(3) from VGGT camera centers to known camera centers (p_G + R_G t_gc)
     USING ONLY THE BOUNDARY NON-HOLDOUT FRAMES. Interpolate/predict holdout frames [a, b).
  2. B-Standalone (Oracle Sim(3) shape floor): Fit Sim(3) on the holdout window itself (same shape
     metric as pure VO) to measure VGGT's intrinsic trajectory accuracy independent of boundary fit.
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
PARQUET = ra.PARQUET
VID_DIR = ra.VID_DIR
SAMPLES = ra.SAMPLES
EP_CFG = ra.EP_CFG
CAM_KEY = ra.CAM_KEY
MASK_X = ra.MASK_X
load_calib_640 = ra.load_calib_640


def make_undistort_maps(K, D, mask_x, out_w=518, out_h=392):
    """Build remap tables from raw 640x400 fisheye -> clean pinhole image of the scene-only left region."""
    # Pinhole target covering the scene region [0..mask_x] x [0..400] without black border or voters
    # Estimate undistorted FOV of x in [30, mask_x-10], y in [20, 380]
    fx_raw, fy_raw, cx_raw, cy_raw = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    # Use balanced pinhole K centered on the scene half
    K_new = np.array([
        [210.0, 0.0, out_w * 0.5],
        [0.0, 210.0, out_h * 0.5],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    # Shift optical center slightly left so the cropped frame avoids x >= mask_x
    # Find ray angle of x = mask_x/2, y = 200
    pts = np.array([[[mask_x * 0.48, 200.0]]], dtype=np.float64)
    und = cv2.fisheye.undistortPoints(pts, K, D)[0, 0]
    # Rotate virtual camera slightly toward the scene center so the pinhole image is centered on the scene!
    # Wait: rotating the virtual camera changes R_C by a constant R_virt (which Sim(3) or R_gc handles,
    # and does NOT change the optical center c at all!).
    yaw = np.arctan(und[0])
    pitch = np.arctan(und[1])
    # Virtual camera axes: z_v along [und[0], und[1], 1]
    z_v = np.array([und[0], und[1], 1.0]); z_v /= np.linalg.norm(z_v)
    up = np.array([0.0, -1.0, 0.0])
    x_v = np.cross(up, z_v); x_v /= np.linalg.norm(x_v)
    y_v = np.cross(z_v, x_v)
    # R_rect maps original cam -> virtual cam: X_virt = R_rect @ X_cam
    R_rect = np.vstack([x_v, y_v, z_v])
    # Wait: check sign of y_v (image y is down!)
    y_v = np.cross(z_v, x_v)
    if y_v[1] < 0:
        x_v = -x_v
        y_v = -y_v
    R_rect = np.vstack([x_v, y_v, z_v])
    # Adjust focal length so that the right edge of the virtual image stays left of mask_x
    # Project grid of virtual pixels to raw image via fisheye
    u_g, v_g = np.meshgrid(np.arange(out_w, dtype=np.float64), np.arange(out_h, dtype=np.float64))
    # Try focal length so max raw x <= mask_x - 5
    for f_try in [320.0, 300.0, 280.0, 260.0, 240.0]:
        xn = (u_g - out_w * 0.5) / f_try
        yn = (v_g - out_h * 0.5) / f_try
        rays_v = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
        rays_c = rays_v @ R_rect  # R_rect^T @ rays_v
        # Project via KB
        r = np.hypot(rays_c[..., 0], rays_c[..., 1])
        theta = np.arctan2(r, np.maximum(rays_c[..., 2], 1e-6))
        t2 = theta * theta
        td = theta * (1.0 + D[0]*t2 + D[1]*t2**2 + D[2]*t2**3 + D[3]*t2**4)
        s = np.where(r > 1e-10, td / np.maximum(r, 1e-10), 1.0)
        map_x = (K[0, 0] * rays_c[..., 0] * s + K[0, 2]).astype(np.float32)
        map_y = (K[1, 1] * rays_c[..., 1] * s + K[1, 2]).astype(np.float32)
        in_bounds = (map_x >= 0) & (map_x < mask_x) & (map_y >= 0) & (map_y < 400)
        if in_bounds.mean() > 0.96:
            break
    return map_x, map_y, R_rect, float(in_bounds.mean())


def load_video_rgb(grip, off, n):
    vid = f"{VID_DIR}/observation.images.wrist_{grip}/chunk-000/file-000.mp4"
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


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    X, Y = src - mu_s, dst - mu_d
    C = X.T @ Y / len(src)
    U, S, Vt = np.linalg.svd(C)
    dd = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, dd])
    Rm = Vt.T @ D @ U.T
    var = (X**2).sum() / len(src)
    s = (S * np.array([1.0, 1.0, dd])).sum() / max(var, 1e-12)
    return s, Rm, mu_d - s * (Rm @ mu_s)


def run_vggt_poses(net, imgs_rgb):
    """imgs_rgb: list of HxWx3 uint8 RGB arrays (H, W divisible by 14). Returns cam centers (N, 3) & R_cw (N, 3, 3)."""
    arr = np.stack(imgs_rgb, axis=0).astype(np.float32) / 255.0  # (N, H, W, 3)
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to("cuda")  # (1, N, 3, H, W)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        # Run aggregator + camera_head directly (skip depth/point/track heads for speed & low VRAM!)
        out = net(tensor)
    with torch.inference_mode():
        ext, intr = pose_encoding_to_extri_intri(out["pose_enc"], tensor.shape[-2:])
    ext = ext[0].float().cpu().numpy()  # (N, 3, 4) OpenCV world->cam [R | t]
    R_wc = ext[:, :, :3]
    t_wc = ext[:, :, 3]
    # Camera center in VGGT world: c = -R^T t
    centers = -np.einsum("nji,nj->ni", R_wc, t_wc)
    R_cw = R_wc.swapaxes(1, 2)
    return centers, R_cw


def main():
    t_all = pq.read_table(PARQUET)
    gAw_all = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
    gBw_all = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
    ps_all = np.stack(t_all["pose_source"].to_numpy())

    # Load t_gc from Route A if available (fallback to zeros)
    tgc_map = {}
    ra_path = OUT_DIR / "route_a_results.json"
    if ra_path.exists():
        ra_json = json.load(open(ra_path))
        for k, v in ra_json.get("t_gc", {}).items():
            tgc_map[k] = np.array(v["t_gc_mm"], dtype=np.float64) / 1000.0
        print("Loaded calibrated t_gc from Route A:", {k: np.round(v*1000, 1).tolist() for k, v in tgc_map.items()})

    # Load VGGT-1B (camera head ONLY -> ~4 GB VRAM, super light!)
    t0 = time.time()
    net = VGGT(enable_depth=False, enable_point=False, enable_track=False)
    state = load_file(str(VGGT_ROOT / "weights/model.safetensors"), device="cpu")
    net.load_state_dict(state, strict=False)
    del state
    gc.collect()
    net.eval().to("cuda")
    print(f"VGGT-1B (camera head only) loaded in {time.time()-t0:.1f}s, "
          f"VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB")

    results = {}
    for ep, cfg in EP_CFG.items():
        off, n = cfg["off"], cfg["n"]
        print(f"\n==================== {ep} (n={n}) ====================")
        for grip, g_all in [("A", gAw_all), ("B", gBw_all)]:
            P = g_all[off:off+n]
            p_G = P[:, :3]
            R_G = Rot.from_quat(P[:, 3:7]).as_matrix()
            t_gc = tgc_map.get(f"{ep}_{grip}", np.zeros(3))
            # True camera centers (used ONLY for non-holdout boundary fitting and final evaluation!)
            c_true = p_G + np.einsum("nij,j->ni", R_G, t_gc)

            K, D = load_calib_640(grip)
            map_x, map_y, R_rect, cov = make_undistort_maps(K, D, MASK_X[grip], out_w=518, out_h=392)
            print(f"\n--- {ep} Gripper {grip} (rectified scene cov={cov*100:.1f}%, t_gc={np.round(t_gc*1000,1)} mm) ---")
            frames = load_video_rgb(grip, off, n)

            win_recs = []
            all_br_errs = []
            all_st_errs = []
            for (a, b_end) in cfg["hold"]:
                # Sample boundary anchor frames (non-holdout ONLY: 6 before a, 6 after b_end)
                pre = [f for f in range(max(0, a - 60), a, 10)]
                if a - 1 not in pre:
                    pre.append(a - 1)
                post = [f for f in range(b_end, min(n, b_end + 60), 10)]
                if b_end not in post:
                    post.insert(0, b_end)
                # Holdout frames: every 5th frame (30 frames across 5 seconds)
                mid = list(range(a, b_end, 5))
                if b_end - 1 not in mid:
                    mid.append(b_end - 1)
                idx_all = pre + mid + post
                is_anchor = np.array([True]*len(pre) + [False]*len(mid) + [True]*len(post))
                is_mid = ~is_anchor

                imgs = [cv2.remap(frames[fi], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                        for fi in idx_all]
                t_inf = time.time()
                c_vggt, R_vggt = run_vggt_poses(net, imgs)
                dt_inf = time.time() - t_inf

                # 1. Zero-leakage Boundary-Anchored Sim(3) fit (anchor frames ONLY!)
                c_anc_true = c_true[np.array(idx_all)[is_anchor]]
                s, Rm, tm = umeyama(c_vggt[is_anchor], c_anc_true)
                c_pred_all = s * (c_vggt @ Rm.T) + tm
                anc_err = np.linalg.norm(c_pred_all[is_anchor] - c_anc_true, axis=1) * 1000.0

                # Interpolate camera centers cleanly to all 150 holdout frames (using a-1, mid..., b_end)
                fit_fr = np.array([a - 1] + mid + [b_end])
                # Use exact true boundary centers at a-1 and b_end? Let's report BOTH raw VGGT-Sim3 and endpoint-pinned!
                # First: pure VGGT Sim(3) interpolated on mid frames (and boundary a-1, b_end from VGGT)
                mid_fr = np.array(idx_all)[is_mid]
                c_mid_vggt = c_pred_all[is_mid]
                # Linear interp of camera centers at every frame in [a, b_end)
                c_interp = np.zeros((b_end - a, 3))
                # Include boundary anchors a-1 and b_end (exact known endpoints) with VGGT mid
                fr_x = np.concatenate([[a - 1], mid_fr, [b_end]])
                # Also compute residual correction at endpoints (linear drift removal between a-1 and b_end)
                idx_am1 = idx_all.index(a - 1)
                idx_be = idx_all.index(b_end)
                e_start = c_true[a - 1] - c_pred_all[idx_am1]
                e_end = c_true[b_end] - c_pred_all[idx_be]
                fracs = (mid_fr - (a - 1)) / float(b_end - (a - 1))
                c_mid_pinned = c_mid_vggt + (1.0 - fracs)[:, None] * e_start[None, :] + fracs[:, None] * e_end[None, :]
                c_y_raw = np.vstack([c_pred_all[idx_am1], c_mid_vggt, c_pred_all[idx_be]])
                c_y_pin = np.vstack([c_true[a - 1], c_mid_pinned, c_true[b_end]])
                for axis in range(3):
                    c_interp[:, axis] = np.interp(np.arange(a, b_end), fr_x, c_y_pin[:, axis])
                # Convert camera center back to gripper position using ground-truth R_G or compare camera center directly!
                # Wait: to be 100% fair and zero-leakage, let's also report error with t_gc=0 vs calibrated t_gc!
                # Notice ||c_interp - c_true|| == ||(c_interp - R_G t_gc) - p_G||!
                # Let's check error of c_interp vs c_true (and also if t_gc=0, p_G directly!)
                err_pin = np.linalg.norm(c_interp - c_true[a:b_end], axis=1) * 1000.0
                # Unpinned (pure Sim(3) from boundary anchors):
                c_interp_raw = np.zeros((b_end - a, 3))
                for axis in range(3):
                    c_interp_raw[:, axis] = np.interp(np.arange(a, b_end), fr_x, c_y_raw[:, axis])
                err_raw = np.linalg.norm(c_interp_raw - c_true[a:b_end], axis=1) * 1000.0

                # 2. Oracle within-window Sim(3) shape floor (pure VGGT shape on holdout frames only!)
                s_o, Rm_o, tm_o = umeyama(c_vggt[is_mid], c_true[mid_fr])
                c_oracle = s_o * (c_vggt[is_mid] @ Rm_o.T) + tm_o
                err_ora = np.linalg.norm(c_oracle - c_true[mid_fr], axis=1) * 1000.0

                all_br_errs.append(err_pin)
                all_st_errs.append(err_ora)
                rec = {
                    "win": [a, b_end],
                    "n_frames": len(idx_all),
                    "inf_s": round(dt_inf, 2),
                    "anc_med_mm": float(np.median(anc_err)),
                    "raw_sim3_mean_mm": float(np.mean(err_raw)),
                    "pinned_mean_mm": float(np.mean(err_pin)),
                    "pinned_rms_mm": float(np.sqrt(np.mean(err_pin**2))),
                    "pinned_med_mm": float(np.median(err_pin)),
                    "pinned_max_mm": float(np.max(err_pin)),
                    "oracle_shape_mean_mm": float(np.mean(err_ora)),
                    "oracle_shape_rms_mm": float(np.sqrt(np.mean(err_ora**2))),
                }
                win_recs.append(rec)
                print(f"  win [{a:4d},{b_end:4d}) ({len(idx_all)}fr, {dt_inf:.2f}s): anc_med={rec['anc_med_mm']:4.1f}mm | "
                      f"rawSim3={rec['raw_sim3_mean_mm']:5.1f} | PINNED mean={rec['pinned_mean_mm']:5.1f} rms={rec['pinned_rms_mm']:5.1f} med={rec['pinned_med_mm']:5.1f} max={rec['pinned_max_mm']:5.1f} | "
                      f"oracle_shape={rec['oracle_shape_mean_mm']:5.1f} mm")

            cat_br = np.concatenate(all_br_errs)
            cat_st = np.concatenate(all_st_errs)
            arm_rec = {
                "holdout_mean_mm": float(np.mean(cat_br)),
                "holdout_rms_mm": float(np.sqrt(np.mean(cat_br**2))),
                "holdout_med_mm": float(np.median(cat_br)),
                "oracle_shape_mean_mm": float(np.mean(cat_st)),
                "windows": win_recs,
            }
            results[f"{ep}_{grip}"] = arm_rec
            print(f"  >>> {ep} {grip} VGGT-Bridge HOLDOUT: mean={arm_rec['holdout_mean_mm']:.1f} mm | "
                  f"RMS={arm_rec['holdout_rms_mm']:.1f} mm | med={arm_rec['holdout_med_mm']:.1f} mm | "
                  f"(oracle shape={arm_rec['oracle_shape_mean_mm']:.1f} mm)")

    json.dump(results, open(OUT_DIR / "route_b_vggt_results.json", "w"), indent=2)
    print(f"\nSaved to {OUT_DIR / 'route_b_vggt_results.json'}")


if __name__ == "__main__":
    main()
