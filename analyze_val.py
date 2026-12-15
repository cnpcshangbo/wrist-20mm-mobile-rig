import pickle, sys, numpy as np, itertools
from val_common import *
files = sys.argv[1:]
R = {}
for f in files:
    d = pickle.load(open(f, "rb")); td = d["args"]["td"]
    for k, v in d["res"].items(): R[(td,)+k] = v
tds = sorted({k[0] for k in R}); cfgs = sorted({(k[5], k[6]) for k in R})
wins = sorted({k[1:5] for k in R})
def arm_means(sel):  # sel: dict win->err array ; 4-arm (or per-arm) mean of frame errors
    arms = {}
    for w, e in sel.items(): arms.setdefault((w[0], w[1]), []).append(e)
    am = {k: float(np.mean(np.concatenate(v))) for k, v in arms.items()}
    return am, float(np.mean(list(am.values()))), float(np.mean([e.mean() for e in sel.values()])), sum(e.mean() < 20 for e in sel.values())
print(f"windows={len(wins)}")
rows = []
for td in tds:
    for m, w in cfgs:
        sel = {wi: R[(td,)+wi+(m, w)]["err"] for wi in wins}
        am, m4, pool, n20 = arm_means(sel)
        rows.append((td, m, w, m4, pool, n20, am))
        print(f"td={td:+.0f} {m}:{w:5.0f} armmean={m4:6.2f} pooled={pool:6.2f} <20={n20}/{len(wins)}  " + " ".join(f"{k[0]}_{k[1]}={v:.2f}" for k, v in sorted(am.items())))
# fusion: average hyb and cpu positions, same td & w
print("--- fusion (0.5*hyb + 0.5*cpu) ---")
for td in tds:
    for wh, wc in [(700, 850), (850, 850), (1000, 1000), (700, 700)]:
        sel = {}
        for wi in wins:
            h = R[(td,)+wi+("hyb", wh)]; c = R[(td,)+wi+("cpu", wc)]
            sel[wi] = np.linalg.norm(0.5*(h["p"]+c["p"]) - h["ref"], axis=1)*1000
        am, m4, pool, n20 = arm_means(sel)
        print(f"td={td:+.0f} hyb{wh}+cpu{wc} armmean={m4:6.2f} pooled={pool:6.2f} <20={n20}")
