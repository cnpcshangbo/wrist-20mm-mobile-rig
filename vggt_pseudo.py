"""Run VGGT-1B (inference only; ~8.8 GiB peak VRAM measured) on rectified wrist frames for the
pseudo validation windows. Images only; no poses enter VGGT.
Cache -> $WRIST_VGGT_PSEUDO_CACHE (default: $WRIST_OUT_DIR/vggt_cache_pseudo)."""
import gc, os, sys, time
import cv2, numpy as np, pyarrow.parquet as pq, torch
from safetensors.torch import load_file
from val_common import *
VGGT_ROOT = Path(os.environ.get("WRIST_VGGT_ROOT", SCRIPT_DIR / "vggt"))  # source/ + weights/model.safetensors
sys.path.insert(0, str(VGGT_ROOT / "source"))
from vggt.models.vggt import VGGT
import route_a_wrist_map_pnp as ra
import route_d_vggt_gyro_ba as rd
t_all = pq.read_table(ra.PARQUET); ps_all = np.stack(t_all["pose_source"].to_numpy())
net = VGGT(enable_depth=False, enable_point=False, enable_track=False)
st = load_file(str(VGGT_ROOT / "weights/model.safetensors"), device="cpu"); net.load_state_dict(st, strict=False); del st; gc.collect()
net.eval().to("cuda")
cfg = ra.EP_CFG["ep1"]
for grip in ("A", "B"):
    rgb, _ = rd.load_video_both(grip, cfg["off"], cfg["n"])
    K, D = ra.load_calib_640(grip)
    map_x, map_y, _, _, _ = rd.make_undistort_maps_clean(K, D, ra.MASK_X[grip])
    ps_g = ps_all[cfg["off"]:cfg["off"]+cfg["n"], 0 if grip == "A" else 1]
    _, _, nh = masks("ep1", cfg, ps_g, True)
    for a, b in PSEUDO["ep1"]:
        idx_all, _ = window_index(a, b, cfg["n"], nh)
        imgs = [cv2.remap(rgb[i], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) for i in idx_all]
        t0 = time.time(); c, R = rd.run_vggt_extri(net, imgs)
        VGGT_PSEUDO_CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(VGGT_PSEUDO_CACHE / f"vggt_ep1_{grip}_{a}_{b}.npz", c_vggt=c, R_cw_vggt=R, idx_all=np.array(idx_all))
        print(grip, a, b, len(idx_all), f"{time.time()-t0:.1f}s", f"peakVRAM={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
    del rgb; gc.collect()
