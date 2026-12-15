"""Shared definitions for the non-holdout pseudo-window validation protocol (claude-kdense arm).
Pseudo windows are 150-frame (5 s) windows carved ONLY from ep1 non-holdout frames, with >=45-frame
non-holdout anchor flanks and 120-frame solver margins that never touch a real holdout window.
They are used to choose hyperparameters / methods WITHOUT looking at the 12 real holdout windows."""
import os
import sys
from pathlib import Path
import numpy as np

# Path configuration (generalized for the public repo, 2026-12-14; same
# pattern as route_f_tdcam_final.py). Defaults assume all route_*.py modules
# sit in one directory (repo layout). On the lab server the original run used
# WRIST_WORK_DIR=~/starpilot, WRIST_ORCA_DIR=~/starpilot/orca-wrist-20mm and
# WRIST_OUT_DIR=~/starpilot/claude-kdense-wrist-20mm.
SCRIPT_DIR = Path(__file__).resolve().parent
WORK = Path(os.environ.get("WRIST_WORK_DIR", SCRIPT_DIR))
ORCA = Path(os.environ.get("WRIST_ORCA_DIR", SCRIPT_DIR))  # tgc_sampson.json lives here
OUT = Path(os.environ.get("WRIST_OUT_DIR", SCRIPT_DIR))    # result pickles / pseudo VGGT cache
MINE = OUT  # name used by val_route_f.py / vggt_pseudo.py in the original run
VGGT_CACHE = Path(os.environ.get("WRIST_VGGT_CACHE", WORK / "self-anchored" / "vggt_cache"))
VGGT_PSEUDO_CACHE = Path(os.environ.get("WRIST_VGGT_PSEUDO_CACHE", OUT / "vggt_cache_pseudo"))
sys.path.insert(0, str(SCRIPT_DIR)); sys.path.insert(0, str(ORCA))
PSEUDO = {"ep1": [(75, 225), (600, 750), (1200, 1350), (1800, 1950)], "ep2": []}


def masks(ep, cfg, ps_g, use_pseudo):
    n = cfg["n"]
    hold_real = np.zeros(n, bool)
    for a, b in cfg["hold"]: hold_real[a:b] = True
    hold = hold_real.copy()
    if use_pseudo:
        for a, b in PSEUDO[ep]: hold[a:b] = True
    non_hold = (~hold) & (ps_g == 1)
    return hold_real, hold, non_hold


def window_index(a, b, n, non_hold):
    pre = [f for f in range(max(0, a - 45), a, 5) if non_hold[f]]
    if a - 1 not in pre and non_hold[a - 1]: pre.append(a - 1)
    post = [f for f in range(b, min(n, b + 45), 5) if non_hold[f]]
    if b not in post and non_hold[b]: post.insert(0, b)
    mid = list(range(a, b, 3))
    if b - 1 not in mid: mid.append(b - 1)
    idx_all = pre + mid + post
    is_anc = np.array([True]*len(pre) + [False]*len(mid) + [True]*len(post))
    return idx_all, is_anc
