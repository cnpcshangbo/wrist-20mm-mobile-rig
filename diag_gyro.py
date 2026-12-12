#!/usr/bin/env python3
"""Diagnostic 1: Measure exact gyro rotation accuracy over the 12 holdout windows
and inspect wrist camera-to-gripper extrinsic R_gi + time offset t_d."""
import json, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
import route_a_wrist_map_pnp as ra

# Paths come from route_a_wrist_map_pnp (WRIST_* env vars with lab-server defaults).
PARQUET = ra.PARQUET
SAMPLES = ra.SAMPLES
EP_CFG = ra.EP_CFG

t_all = pq.read_table(PARQUET)
gAw_all = np.stack(t_all["observation.gripper_A.pose_world"].to_numpy())
gBw_all = np.stack(t_all["observation.gripper_B.pose_world"].to_numpy())
hw_all = np.stack(t_all["observation.head.pose_world"].to_numpy())
ps_all = np.stack(t_all["pose_source"].to_numpy())

def rot_angle_deg(R1, R2):
    dR = R1.swapaxes(-1, -2) @ R2
    tr = np.clip((dR[..., 0, 0] + dR[..., 1, 1] + dR[..., 2, 2] - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(tr))

def integrate_gyro_steps(t_imu, gyro, t_frames, bias=np.zeros(3)):
    """Integrate gyro between consecutive frame timestamps t_frames[k] -> t_frames[k+1]."""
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

def fit_Rgi_and_bias(R_G, t_imu, gyro, t_frames, non_hold_mask, td_ms=0.0):
    """Fit R_gi (IMU -> Gripper) and gyro bias on non-holdout frames using step rotations."""
    tf = t_frames + td_ms * 1e-3
    dR_i = integrate_gyro_steps(t_imu, gyro, tf, bias=np.zeros(3))
    # Gripper step rotations: dR_G = R_G[k]^T R_G[k+1]
    dR_g = R_G[:-1].swapaxes(1, 2) @ R_G[1:]
    valid = non_hold_mask[:-1] & non_hold_mask[1:]
    w_g = Rot.from_matrix(dR_g[valid]).as_rotvec()
    w_i = Rot.from_matrix(dR_i[valid]).as_rotvec()
    # Filter to non-trivial rotations
    # Procrustes: w_g ≈ R_gi @ (w_i - b*dt)
    dt_med = np.median(np.diff(tf))
    b = np.zeros(3)
    for _ in range(5):
        X = w_i - b * dt_med
        Y = w_g
        U, _, Vt = np.linalg.svd(Y.T @ X)
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R_gi = U @ D @ Vt
        # Update bias
        err_i = (R_gi.T @ Y.T).T - w_i
        b = -np.mean(err_i, axis=0) / dt_med
    # Recompute dR_i with bias
    dR_i = integrate_gyro_steps(t_imu, gyro, tf, bias=b)
    # Step error
    pred_dR_g = R_gi @ dR_i @ R_gi.T
    step_err = rot_angle_deg(pred_dR_g[valid], dR_g[valid])
    return R_gi, b, dR_i, np.median(step_err), np.percentile(step_err, 90)

for ep, cfg in EP_CFG.items():
    off, n = cfg["off"], cfg["n"]
    hold = np.zeros(n, dtype=bool)
    for a, b in cfg["hold"]:
        hold[a:b] = True
    traj_L = pq.read_table(f"{cfg['dir']}/trajectories/left_hand.parquet")
    t_frames = traj_L["t_rel_s"].to_numpy()
    print(f"\n================ {ep} (n={n}) ================")
    for grip, imu_name, g_all in [
        ("A", "left_hand", gAw_all),
        ("B", "right_hand", gBw_all),
    ]:
        P = g_all[off:off+n]
        R_G = Rot.from_quat(P[:, 3:7]).as_matrix()
        ps = ps_all[off:off+n, 0 if grip == "A" else 1] == 1
        non_hold = (~hold) & ps
        imu = pq.read_table(f"{cfg['dir']}/imu/{imu_name}.parquet")
        t_imu = imu["t_rel_s"].to_numpy()
        gyro = np.column_stack([imu["gyro_x"].to_numpy(), imu["gyro_y"].to_numpy(), imu["gyro_z"].to_numpy()])
        # Sweep td_ms to find best alignment on non-holdout
        best = None
        for td in np.linspace(-15, 15, 31):
            R_gi, bias, dR_i, med_e, p90_e = fit_Rgi_and_bias(R_G, t_imu, gyro, t_frames, non_hold, td_ms=td)
            if best is None or med_e < best[0]:
                best = (med_e, p90_e, td, R_gi, bias, dR_i)
        med_e, p90_e, td, R_gi, bias, dR_i = best
        print(f"Gripper {grip}: best td={td:+.1f} ms | step err med={med_e:.3f} deg p90={p90_e:.3f} deg | bias={np.round(bias, 5)}")
        # Now evaluate pure gyro integration across each holdout window (forward-only AND endpoint-slerp-corrected!)
        for (a, b) in cfg["hold"]:
            # Forward from a-1 to b (b - (a - 1) = b - a + 1 steps -> b - a + 2 poses)
            R_fwd = np.zeros((b - a + 2, 3, 3))
            R_fwd[0] = R_G[a - 1]
            for k in range(a - 1, b):
                R_fwd[k - (a - 1) + 1] = R_fwd[k - (a - 1)] @ (R_gi @ dR_i[k] @ R_gi.T)
            # Endpoint drift at frame b: R_err_end = R_fwd[-1]^T @ R_G[b]
            d_end = Rot.from_matrix(R_fwd[-1].T @ R_G[b]).as_rotvec()
            end_deg = np.degrees(np.linalg.norm(d_end))
            # Distribute drift linearly in tangent space (exact constant-bias correction over window!)
            R_br = np.zeros((b - a, 3, 3))
            L = float(b - (a - 1))
            for i in range(b - a):
                frac = (i + 1) / L
                R_br[i] = R_fwd[i + 1] @ Rot.from_rotvec(frac * d_end).as_matrix()
            err_fwd = rot_angle_deg(R_fwd[1:b-a+1], R_G[a:b])
            err_br = rot_angle_deg(R_br, R_G[a:b])
            print(f"  win [{a:4d},{b:4d}): fwd med={np.median(err_fwd):.2f} max={err_fwd.max():.2f} end={end_deg:.2f} deg | bridged med={np.median(err_br):.2f} p90={np.percentile(err_br,90):.2f} max={err_br.max():.2f} deg")
