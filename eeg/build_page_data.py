"""Compact data for the Page: per-unit scalar rows + per-dataset pooled views (violin histogram, time curves, channel maps)."""
import json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
d = json.load(open(HERE / "results" / "viz_data.json"))
ga = {(r["dataset"], r["subject"], r["session"]): r for r in __import__("pandas").read_csv(str(HERE / "results" / "gate_analysis_units.csv"), dtype={"subject": str, "session": str}).to_dict("records")}
ORDER = ["BNCI2014_001", "ds005342", "ds005342_allcues", "nm000309", "synthetic"]
edges = np.arange(0.08, 0.7401, 0.02)
units, groups = [], []
for gi, ds in enumerate(ORDER):
    us = [u for u in d["units"] if u["dataset"] == ds]
    if not us: continue
    us.sort(key=lambda u: (int(u["subject"]), str(u["session"])))
    for u in us:
        g = ga[(u["dataset"], u["subject"], u["session"])]
        n = lambda x: None if x != x else round(float(x), 3)
        units.append([gi, int(u["subject"]), u["session"][:5] if ds == "BNCI2014_001" else "", u["n_trials"], round(u["mean_occupancy"], 4), round(u["pass_rate"], 3), round(u["auc_oof"], 3),
                      round(u["mean_occupancy_shuffled_labels"], 4), n(u["acc_when_pass"]), n(u["acc_when_fail"]), round(u["mean_higuchi_broad"], 3), round(u["mean_katz_broad"], 2), n(g["adj_gap"])])
    occ = np.concatenate([u["trial_occupancy"] for u in us])
    hist = np.histogram(np.clip(occ, 0.0801, 0.7399), bins=edges)[0].tolist()
    L = min(len(u["time_centers_s"]) for u in us)
    tc = us[0]["time_centers_s"][:L]
    cl = us[0]["classes"]
    tC = [np.round(np.mean([u["time_occupancy_by_class"][c][:L] for u in us], axis=0), 4).tolist() for c in cl]
    tS = [np.round(np.std([u["time_occupancy_by_class"][c][:L] for u in us], axis=0), 4).tolist() for c in cl]
    chn = us[0]["ch_names"]
    fd = [[np.round(np.mean([u["channel_fractal"][m][c] for u in us], axis=0) * 1000).astype(int).tolist() for c in cl] for m in ("higuchi|broad", "katz|broad")]
    ss = np.round(np.mean([u["channel_subspace_share"] for u in us], axis=0) * 100).astype(int).tolist()
    groups.append(dict(ds=ds, cl=cl, nch=len(chn), T=us[0]["trial_sec"], ntr=int(sum(u["n_trials"] for u in us)), nu=len(us), h=hist, tc=tc, tC=tC, tS=tS, ch=" ".join(chn), fd=fd, ss=ss, k=us[0]["subspace_dim"], dd=us[0]["n_signature_features"]))
    assert all(u["ch_names"] == chn for u in us), ds
out = dict(units=units, groups=groups)
s = json.dumps(out, separators=(",", ":"))
open(HERE / "results" / "page_data_v2.json", "w").write(s); print(len(s))
