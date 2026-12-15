# Pre-registered selection (written 2026-12-14T17:58:09-05:00, BEFORE any new config was scored on the 12 real holdout windows)

Selection rule: argmin of 4-arm... (here 2-arm, ep1 only) mean error over the 8 ep1 pseudo-holdout windows
(PSEUDO in val_common.py), over grid td_cam in {-4,0,+4} ms x w_acc in {500..100000}; solver code = arm 3's
route_f_precision_viba.solve_route_f, unchanged. All other knobs frozen at arm 3's values (hub=2.0, wdg=1.0,
vsig=0.035 hybrid, st0 for CPU, delta_bg, rot-grav Jacobian, gyro-KLT fixed, Orca T_gc).

- Route G-CPU (no VGGT/GPU):  td_cam=+4 ms, w_acc=20000   (validation 12.74 mm; arm-3 F-CPU config scores 22.47 on same windows)
- Route G+    (cached VGGT):  td_cam= 0 ms, w_acc=12000   (validation 13.81 mm; arm-3 F+ config scores 23.31 on same windows)
- Hybrid/CPU 50/50 fusion: NOT selected (12.85 > 12.74).

These two configs will be run ONCE on the 12 real holdout windows and reported whatever the outcome.
Any further real-holdout runs (w_acc sweep) are sensitivity analysis only and are labelled as such.
