"""Robustness of rank persistence (no model involved) to the regime length and to equal- vs value-weighting.
-> results/tables/fr_persistence_windows.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wss.data import FACTORS, FRENCH_CONCEPTS, FRENCH_DIR, _read_french_block, load_french_concepts  # noqa: E402
from wss.design import simplex_centroid  # noqa: E402
from wss.french import block_datasets  # noqa: E402

RESP = ["AnnRet", "ExcRet", "SysRisk", "TotRisk", "AbsWin", "RelWin", "Sharpe"]


def equal_weighted():
    """Same concepts from the equal-weighted blocks of the French files (second monthly block)."""
    cols = {}
    for k, (fn, col) in FRENCH_CONCEPTS.items():
        cols[k] = _read_french_block(FRENCH_DIR / fn, block=1)[col]
    ff = _read_french_block(FRENCH_DIR / "F-F_Research_Data_Factors.csv")
    out = pd.DataFrame(cols)
    out["MKT"] = ff["Mkt-RF"] + ff["RF"]
    out["RF"] = ff["RF"]
    return out.loc["1963-07":].dropna()


rows = []
W = simplex_centroid(6)
for label, data in [("value-weighted", load_french_concepts()), ("equal-weighted", equal_weighted())]:
    for months in (36, 60, 120):
        fd, bl = block_datasets(W, block_months=months, data=data)
        for r in RESP:
            M = np.array([fd[fd.block == b].sort_values("id")[r].to_numpy() for b in bl.block])
            rho = np.array([stats.spearmanr(M[i], M[i + 1])[0] for i in range(len(M) - 1)])
            rows.append({"weighting": label, "months": months, "response": r, "n_transitions": rho.size,
                         "mean_rho": rho.mean(), "share_positive": (rho > 0).mean(),
                         "p_wilcoxon": stats.wilcoxon(rho).pvalue if rho.size >= 6 else np.nan})
T = pd.DataFrame(rows)
T.to_csv(ROOT / "results/tables/fr_persistence_windows.csv", index=False)
print(T.pivot_table(index=["weighting", "response"], columns="months", values="mean_rho").round(2))
print(T.pivot_table(index=["weighting", "response"], columns="months", values="p_wilcoxon").round(3))
