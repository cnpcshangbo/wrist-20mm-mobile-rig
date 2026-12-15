#!/usr/bin/env python3
"""One-click demo: why online VCE adaptive weighting matters (SYNTHETIC data).

This demo does NOT run the real pipeline and does NOT use any Starpilot data.
It isolates the core mechanism of Route D-CPU in a small synthetic
visual-inertial smoothing problem you can run anywhere in seconds:

  - A 5 s gap-bridging window: position anchors at both ends (like the
    head-camera cube anchors outside a holdout window), noisy visual
    position observations inside the gap, and accelerometer factors.
  - In one window the gyro bridge is tilt-corrupted, so gravity leaks into
    the accelerometer as a constant horizontal bias -- the exact failure
    mode that produced the 36.51 mm window on the real rig.
  - Fixed tuned accel weight: the corrupted window sags badly.
  - Online Foerstner-style VCE: the accel variance component is estimated
    from residuals + redundancy, the weight drops automatically, and the
    window is recovered. On the clean window VCE matches the fixed weight.

What this proves: the weight-adaptation mechanism, in isolation.
What it does not prove: the 11.515 mm headline -- that needs the real data
and the full pipeline (see README "Reproduce the headline numbers").

Usage:  python3 demo.py [--plot demo_output.png] [--seed 0]
Deps:   numpy, matplotlib only.
"""
import argparse

import numpy as np


def solve_window(z_vis, a_meas, dt, w_acc, w_vis=1.0/0.04**2, anchor_w=1.0/0.002**2):
    """Linear least-squares smoother for 1-D position over the gap.

    Unknowns: positions p[0..n-1]. Factors:
      - visual observations p_i ~= z_vis_i          (weight w_vis)
      - accel factors (p_{i+1}-2p_i+p_{i-1})/dt^2 ~= a_meas_i (weight w_acc)
      - anchors p_0 = z_vis_0, p_{n-1} = z_vis_{n-1} (strong, gap edges)
    Returns p and the accel-factor residuals.
    """
    n = len(z_vis)
    rows, rhs, wts = [], [], []
    for i in range(0, n, 10):  # sparse visual fixes inside the gap (weak PnP)
        r = np.zeros(n); r[i] = 1.0
        rows.append(r); rhs.append(z_vis[i]); wts.append(w_vis)
    for i in range(1, n - 1):
        r = np.zeros(n)
        r[i - 1] += 1.0 / dt**2; r[i] -= 2.0 / dt**2; r[i + 1] += 1.0 / dt**2
        rows.append(r); rhs.append(a_meas[i]); wts.append(w_acc)
    for i in (0, n - 1):
        r = np.zeros(n); r[i] = 1.0
        rows.append(r); rhs.append(z_vis[i]); wts.append(anchor_w)
    A = np.array(rows); b = np.array(rhs); W = np.diag(wts)
    p = np.linalg.solve(A.T @ W @ A, A.T @ W @ b)
    accel_resid = np.array([(p[i + 1] - 2 * p[i] + p[i - 1]) / dt**2 - a_meas[i]
                            for i in range(1, n - 1)])
    return p, accel_resid


def vce_weight(z_vis, a_meas, dt, w_init, iters=6):
    """Foerstner-style variance component estimation for the accel group.

    sigma2_acc = (r^T W r) / redundancy, redundancy approximated by the
    number of accel factors minus the effective dof they absorb (here a
    fixed fraction, mirroring the Schur-redundancy floor in the real
    solver). Weight = 1/sigma2, iterated to convergence.
    """
    w = w_init
    for _ in range(iters):
        _, resid = solve_window(z_vis, a_meas, dt, w)
        redundancy = max(len(resid) * 0.5, 3.0)
        sigma2 = float(resid @ resid) / redundancy
        # bounded update, mirroring the real solver's weight limits
        w_new = float(np.clip(1.0 / max(sigma2, 1e-9), w_init / 1000.0, w_init * 1.5))
        if abs(np.log(w_new / w)) < 0.05:
            w = w_new
            break
        w = w_new
    return w


def run(seed=0, plot_path="demo_output.png"):
    rng = np.random.default_rng(seed)
    fps, T = 30.0, 5.0
    n = int(fps * T)
    t = np.arange(n) / fps
    dt = 1.0 / fps
    # Ground-truth 1-D wrist motion inside the gap (smooth manipulation arc)
    p_true = 0.18 * np.sin(2 * np.pi * 0.35 * t) + 0.05 * np.sin(2 * np.pi * 0.9 * t + 0.7)
    a_true = np.gradient(np.gradient(p_true, dt), dt)
    # Visual observations: ~40 mm noise (weak monocular wrist PnP in-gap)
    z_vis = p_true + rng.normal(0, 0.04, n)  # weak wrist PnP inside the gap
    # Accelerometer: clean noise vs tilt-corrupted (gravity leak ~0.35 m/s^2)
    a_clean = a_true + rng.normal(0, 0.02, n)
    a_corr = a_true + 0.35 + rng.normal(0, 0.02, n)

    # Fixed weight tuned on the clean window (grid search, like a tuned w_acc)
    grid = np.logspace(0, 5, 80)
    errs = [np.mean(np.abs(solve_window(z_vis, a_clean, dt, w)[0] - p_true)) for w in grid]
    w_fixed = float(grid[int(np.argmin(errs))])

    results = {}
    for name, a_meas in [("clean window", a_clean), ("tilt-corrupted window", a_corr)]:
        p_fix, _ = solve_window(z_vis, a_meas, dt, w_fixed)
        w_vce = vce_weight(z_vis, a_meas, dt, w_fixed)
        p_vce, _ = solve_window(z_vis, a_meas, dt, w_vce)
        results[name] = dict(
            p_fix=p_fix, p_vce=p_vce, w_vce=w_vce,
            err_fix=np.mean(np.abs(p_fix - p_true)) * 1000,
            err_vce=np.mean(np.abs(p_vce - p_true)) * 1000,
        )
        print(f"{name:24s} fixed w={w_fixed:9.4f}  err={results[name]['err_fix']:6.2f} mm | "
              f"VCE w={w_vce:9.4f}  err={results[name]['err_vce']:6.2f} mm")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), dpi=150)
    for col, name in enumerate(["clean window", "tilt-corrupted window"]):
        r = results[name]
        ax = axes[0, col]
        ax.plot(t, p_true * 1000, "k-", lw=2, label="ground truth")
        ax.plot(t, r["p_fix"] * 1000, color="#E69F00", lw=1.6,
                label=f"fixed weight ({r['err_fix']:.1f} mm)")
        ax.plot(t, r["p_vce"] * 1000, color="#0072B2", lw=1.6,
                label=f"online VCE ({r['err_vce']:.1f} mm)")
        ax.set_title(name); ax.set_ylabel("position (mm)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax = axes[1, col]
        ax.plot(t, np.abs(r["p_fix"] - p_true) * 1000, color="#E69F00", lw=1.6, label="fixed")
        ax.plot(t, np.abs(r["p_vce"] - p_true) * 1000, color="#0072B2", lw=1.6, label="VCE")
        ax.axhline(20, color="#D55E00", ls="--", lw=1.2, label="20 mm bar")
        ax.set_xlabel("time in 5 s gap (s)"); ax.set_ylabel("|error| (mm)")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle("Synthetic demo: online VCE recovers the tilt-corrupted window\n"
                 "(mechanism isolation only -- not the real pipeline or data)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight")
    print(f"plot saved to {plot_path}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plot", default="demo_output.png")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(seed=args.seed, plot_path=args.plot)
