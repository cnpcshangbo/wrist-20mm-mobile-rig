#!/usr/bin/env bash
# Reproduce the Route D+ headline number (18.6 mm 4-arm mean) from a clean copy
# of this package. Runs: hand-eye calibration, then Route D+, then compares the
# fresh 4-arm mean against reference/route_d_plus_results.json.
# Env vars (see README.md): WRIST_DATA_ROOT, WRIST_SAMPLES_DIR, WRIST_VGGT_ROOT,
# WRIST_OUT_DIR. PY selects the python (default: python3).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python3}"
export WRIST_OUT_DIR="${WRIST_OUT_DIR:-$PWD}"

echo "== step 1/2: hand-eye calibration (CPU) =="
"$PY" calibrate_tgc_sampson.py

echo "== step 2/2: Route D+ (~7 min, ~4.2 GiB VRAM) =="
"$PY" -u route_d_plus_accel.py

"$PY" - <<'PYEOF'
import json
fresh = json.load(open("route_d_plus_results.json"))
ref = json.load(open("reference/route_d_plus_results.json"))
keys = ["ep1_A", "ep1_B", "ep2_A", "ep2_B"]
fm = [fresh[k]["holdout_mean_mm"] for k in keys]
rm = [ref[k]["holdout_mean_mm"] for k in keys]
fmean = sum(fm) / len(fm)
rmean = sum(rm) / len(rm)
print(f"fresh  per-arm means: {[round(x, 1) for x in fm]} -> 4-arm mean {fmean:.1f} mm")
print(f"reference per-arm means: {[round(x, 1) for x in rm]} -> 4-arm mean {rmean:.1f} mm")
print(f"difference: {abs(fmean - rmean):.2f} mm (tolerance 0.5 mm)")
print("PASS: reproduced 18.6 mm headline" if abs(fmean - rmean) <= 0.5
      else "MISMATCH: numbers differ - do not adjust, diagnose (data version, weights revision, environment)")
PYEOF
