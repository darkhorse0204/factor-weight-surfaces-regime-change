"""External-validation laboratory built from the Kenneth R. French Data Library.

Six long-only "concept" portfolios (value-weighted, monthly rebalanced by French) stand in for the
six stock-picking concepts of Liu & Yeh (2017):

    BP  -> top quintile of book-to-market            (Portfolios_Formed_on_BE-ME, "Hi 20")
    ROE -> top quintile of operating profitability    (Portfolios_Formed_on_OP,    "Hi 20")
    SP  -> top quintile of cash-flow-to-price         (Portfolios_Formed_on_CF-P,  "Hi 20")  [S/P proxy]
    RET -> top decile of prior (t-12..t-2) return     (10_Portfolios_Prior_12_2,   "Hi PRIOR")
    MV  -> top quintile of market equity              (Portfolios_Formed_on_ME,    "Hi 20")
    SR  -> bottom quintile of pre-ranking beta        (Portfolios_Formed_on_BETA,  "Lo 20")

A weight vector w on the simplex defines the monthly portfolio return r_t(w) = sum_i w_i r_{i,t}
(a *portfolio-mixing* construction; Liu & Yeh score and rank individual stocks -- an *integrated*
construction -- which cannot be reproduced without firm-level data). Performance indicators are
computed per 5-year block of 20 quarters exactly in the form of the UCI data set:

    AnnRet  annualised geometric return
    ExcRet  quarterly CAPM alpha   (R - Rf = a + b (Rm - Rf) + e)
    SysRisk CAPM beta
    TotRisk standard deviation of quarterly returns
    AbsWin  share of quarters with R > 0
    RelWin  share of quarters with R > Rm
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FACTORS, load_french_concepts


def quarterly(monthly: pd.DataFrame) -> pd.DataFrame:
    """Compound monthly simple returns into non-overlapping 3-month returns, starting at the first month."""
    n = len(monthly) // 3 * 3
    m = monthly.iloc[:n]
    g = np.arange(n) // 3
    q = (1 + m).groupby(g).prod() - 1
    q.index = [m.index[i * 3] for i in range(len(q))]
    return q


def indicators(R: np.ndarray, Rm: np.ndarray, Rf: np.ndarray) -> dict:
    """R: (Q, k) quarterly returns of k portfolios; Rm, Rf: (Q,) market and risk-free quarterly returns."""
    Q = R.shape[0]
    ann = np.prod(1 + R, axis=0) ** (4.0 / Q) - 1
    xm = Rm - Rf
    X = np.column_stack([np.ones(Q), xm])
    coef, *_ = np.linalg.lstsq(X, R - Rf[:, None], rcond=None)
    return {
        "AnnRet": ann,
        "ExcRet": coef[0],
        "SysRisk": coef[1],
        "TotRisk": R.std(axis=0, ddof=1),
        "AbsWin": (R > 0).mean(0),
        "RelWin": (R > Rm[:, None]).mean(0),
    }


def sharpe_monthly(rm: np.ndarray, rf: np.ndarray) -> np.ndarray:
    ex = rm - rf[:, None]
    return ex.mean(0) / ex.std(0, ddof=1) * np.sqrt(12)


def block_datasets(W: np.ndarray, start="1963-07", block_months=60, data=None):
    """Return (long DataFrame of indicators for each block x design point, block table)."""
    data = load_french_concepts(start) if data is None else data
    n_blocks = len(data) // block_months
    rows, blocks = [], []
    for b in range(n_blocks):
        mb = data.iloc[b * block_months:(b + 1) * block_months]
        rm = mb[FACTORS].to_numpy() @ W.T                       # (60, n_design) monthly portfolio returns
        port = pd.DataFrame(rm, index=mb.index)
        q = quarterly(port).to_numpy()
        qm = quarterly(mb[["MKT", "RF"]])
        ind = indicators(q, qm["MKT"].to_numpy(), qm["RF"].to_numpy())
        ind["Sharpe"] = sharpe_monthly(rm, mb["RF"].to_numpy())
        lab = f"B{b + 1:02d}"
        blocks.append({"block": lab, "start": str(mb.index[0]), "end": str(mb.index[-1])})
        for j in range(W.shape[0]):
            r = {"block": lab, "id": j + 1, **{f: W[j, i] for i, f in enumerate(FACTORS)}}
            r.update({k: float(v[j]) for k, v in ind.items()})
            rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(blocks)


def portfolio_path(weights_by_date: pd.DataFrame, data: pd.DataFrame) -> pd.Series:
    """Monthly returns of a strategy whose weights (rows indexed by the first holding month) are
    held until the next rebalancing date (monthly rebalanced back to target weights)."""
    w = weights_by_date.reindex(data.index).ffill().dropna()
    r = (w[FACTORS].to_numpy() * data.loc[w.index, FACTORS].to_numpy()).sum(1)
    return pd.Series(r, index=w.index)
