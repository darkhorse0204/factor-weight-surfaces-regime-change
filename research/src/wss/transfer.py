"""Cross-regime transfer and decision-level analysis shared by the UCI and French studies."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import coverage, rmse, shape_r2, spearman

# objective name -> (how to compute from a response table, maximise?)
OBJECTIVES = {
    "AnnRet": (lambda t: t["AnnRet"], True),
    "ExcRet": (lambda t: t["ExcRet"], True),
    "RelWin": (lambda t: t["RelWin"], True),
    "RetRisk": (lambda t: t["AnnRet"] / t["TotRisk"], True),
    "TotRisk": (lambda t: t["TotRisk"], False),
    "SysRisk": (lambda t: t["SysRisk"], False),
}


def transfer_table(obs: pd.DataFrame, pred: pd.DataFrame, pairs, responses, unit="period"):
    """obs: long table (unit, id, responses...). pred: (train, response, model, id, pred, lo, hi).
    pairs: list of (train_label, target_label, train_units). Adds a 'Persistence' pseudo-model whose
    prediction is the average observed response over the training units."""
    rows = []
    obs_i = obs.set_index([unit, "id"]).sort_index()
    for train, target, train_units in pairs:
        y_t = obs_i.loc[target]
        for r in responses:
            y = y_t[r].to_numpy()
            pers = np.mean([obs_i.loc[u][r].to_numpy() for u in train_units], axis=0)
            preds = {"Persistence": (pers, None, None)}
            sub = pred[(pred.train == train) & (pred.response == r)]
            for m, g in sub.groupby("model"):
                g = g.sort_values("id")
                lo = g["lo"].to_numpy() if g["lo"].notna().all() else None
                hi = g["hi"].to_numpy() if g["hi"].notna().all() else None
                preds[m] = (g["pred"].to_numpy(), lo, hi)
            for m, (p, lo, hi) in preds.items():
                rows.append({"train": train, "target": target, "response": r, "model": m,
                             "spearman": spearman(y, p), "shape_r2": shape_r2(y, p), "rmse": rmse(y, p),
                             "coverage90": coverage(y, lo, hi) if lo is not None else np.nan})
    return pd.DataFrame(rows)


def decision_table(obs: pd.DataFrame, pred: pd.DataFrame, pairs, ew_id: int, unit="period"):
    """For each (train -> target) pair and objective, every model selects the design point with the
    best *predicted* objective; we record the realised percentile of that point in the target unit,
    its regret versus the ex-post best design point and its gain over equal weights (EW)."""
    rows = []
    obs_i = obs.set_index([unit, "id"]).sort_index()
    for train, target, train_units in pairs:
        tgt = obs_i.loc[target].sort_index()
        hist = pd.concat([obs_i.loc[u] for u in train_units]).groupby(level=0).mean().sort_index()
        p = pred[pred.train == train].pivot_table(index=["model", "id"], columns="response", values="pred")
        cands = {"Persistence": hist}
        for m in p.index.get_level_values(0).unique():
            cands[m] = p.loc[m].sort_index()
        for obj, (fn, maximise) in OBJECTIVES.items():
            real = fn(tgt).to_numpy()
            sgn = 1 if maximise else -1
            pct = stats.rankdata(sgn * real) / len(real)       # 1 = best of the 63 points
            best = (sgn * real).max()
            ew = sgn * real[ew_id - 1]
            for m, tab in cands.items():
                try:
                    score = sgn * fn(tab).to_numpy()
                except KeyError:
                    continue
                if np.allclose(score, score[0]):
                    continue                                   # constant predictor cannot choose
                j = int(np.argmax(score))
                rows.append({"train": train, "target": target, "objective": obj, "model": m,
                             "chosen_id": j + 1, "percentile": pct[j],
                             "regret": best - sgn * real[j], "gain_vs_EW": sgn * real[j] - ew})
            rows.append({"train": train, "target": target, "objective": obj, "model": "EW",
                         "chosen_id": ew_id, "percentile": pct[ew_id - 1], "regret": best - ew, "gain_vs_EW": 0.0})
    return pd.DataFrame(rows)
