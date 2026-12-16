"""Extra inference robustness: bootstrap block length, BART-MinRisk vs MV-MinVar, Holm-adjusted decision tests.
-> results/tables/robust_inference.csv, results/stats_fr.json['robust']"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wss.metrics import block_bootstrap_sharpe_diff, holm
R = pd.read_csv(ROOT / "results/fr_rolling_returns.csv", index_col=0)
rf = R["RF"].to_numpy()
rows = []
for a, b in [("BART-Sharpe", "EW"), ("BART-MinRisk", "EW"), ("MV-MinVar", "EW"), ("MV-MaxSharpe", "EW"), ("BART-MinRisk", "MV-MinVar")]:
    for blk in (6, 12, 24):
        d, p, ci = block_bootstrap_sharpe_diff(R[a].to_numpy() - rf, R[b].to_numpy() - rf, n_boot=4000, block=blk, seed=11)
        rows.append({"a": a, "b": b, "block": blk, "sharpe_diff": d, "p": p, "ci_lo": ci[0], "ci_hi": ci[1]})
T = pd.DataFrame(rows)
T.to_csv(ROOT / "results/tables/robust_inference.csv", index=False)
print(T.round(3).to_string())
s = json.loads((ROOT / "results/stats_fr.json").read_text())
dec = s["fr_decision_vs_ew"]
objs = ["AnnRet", "ExcRet", "RelWin", "RetRisk", "TotRisk", "SysRisk"]
ps = [dec[o]["BART"]["p"] for o in objs]
adj = holm(ps)
s["robust"] = {"blocks": rows, "decision_holm_BART": dict(zip(objs, map(float, adj)))}
(ROOT / "results/stats_fr.json").write_text(json.dumps(s, indent=2))
print(dict(zip(objs, np.round(adj, 4))))
