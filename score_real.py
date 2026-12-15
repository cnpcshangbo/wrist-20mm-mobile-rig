"""Score real-holdout pickles with arm 3's exact metric definitions (4-arm mean of per-arm frame means,
pooled = mean of 12 window means, 4-arm RMS/median = mean of per-arm RMS/median, <20 count, ps==1)."""
import pickle, sys, json, numpy as np
def score(R, mode, w):
    arms = {}; wm = {}; arms_ps1 = {}
    for k, v in R.items():
        if (k[4], k[5]) != (mode, w): continue
        arms.setdefault(k[:2], []).append(v["err"]); arms_ps1.setdefault(k[:2], []).append(v["err"][v["ps"] == 1])
        wm[f"{k[0]}_{k[1]} [{k[2]},{k[3]})"] = float(v["mean"])
    order = [("ep1","A"),("ep1","B"),("ep2","A"),("ep2","B")]
    am = [float(np.concatenate(arms[o]).mean()) for o in order]
    return dict(per_arm=[round(x,2) for x in am], arm4=round(float(np.mean(am)),3),
        arm4_ps1=round(float(np.mean([np.concatenate(arms_ps1[o]).mean() for o in order])),3),
        pooled=round(float(np.mean(list(wm.values()))),3),
        rms4=round(float(np.mean([np.sqrt((np.concatenate(arms[o])**2).mean()) for o in order])),2),
        med4=round(float(np.mean([np.median(np.concatenate(arms[o])) for o in order])),2),
        lt20=sum(x < 20 for x in wm.values()), windows={k: round(x,2) for k, x in sorted(wm.items())})
if __name__ == "__main__":
    out = {}
    for f in sys.argv[1:]:
        d = pickle.load(open(f, "rb"))
        for (mode, w) in sorted({(k[4], k[5]) for k in d["res"]}):
            s = score(d["res"], mode, w); out[f"{f}:{mode}:{w:.0f}"] = s
            print(f, mode, w, {k: v for k, v in s.items() if k != "windows"})
    json.dump(out, open("score_" + "_".join(x.replace(".pkl","") for x in sys.argv[1:])[:120] + ".json", "w"), indent=1)
