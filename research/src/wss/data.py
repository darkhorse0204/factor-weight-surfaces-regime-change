"""Data access for (i) the UCI Stock Portfolio Performance data set and
(ii) Kenneth R. French Data Library portfolio returns used for external validation.

All raw files are stored under data/raw with SHA-256 checksums so that every
result in the paper can be traced back to byte-identical inputs.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

UCI_XLSX = RAW / "uci" / "stock portfolio performance data set.xlsx"
UCI_SHA256 = "c943fcfaf6057e5f07865a0856ea9be1d5a0541ff7b386adc5cd9d5f80740021"

FACTORS = ["BP", "ROE", "SP", "RET", "MV", "SR"]
FACTOR_LABELS = {
    "BP": "Large B/P", "ROE": "Large ROE", "SP": "Large S/P",
    "RET": "Large prior-quarter return", "MV": "Large market value", "SR": "Small systematic risk",
}
RESPONSES = ["AnnRet", "ExcRet", "SysRisk", "TotRisk", "AbsWin", "RelWin"]
RESPONSE_LABELS = {
    "AnnRet": "Annual return", "ExcRet": "Excess return", "SysRisk": "Systematic risk",
    "TotRisk": "Total risk", "AbsWin": "Absolute win rate", "RelWin": "Relative win rate",
}
PERIODS = ["P1", "P2", "P3", "P4"]
PERIOD_SHEETS = {"P1": "1st period", "P2": "2nd period", "P3": "3rd period", "P4": "4th period", "ALL": "all period"}
PERIOD_SPANS = {"P1": "1990Q4-1995Q3", "P2": "1995Q4-2000Q3", "P3": "2000Q4-2005Q3",
                "P4": "2005Q4-2010Q3", "ALL": "1990Q4-2010Q3"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_design_weights(w: np.ndarray) -> np.ndarray:
    """Replace the rounded weights stored in the workbook (0.167, 0.333, ...) by the exact
    simplex-centroid values 1/k on the k non-zero components."""
    w = np.asarray(w, float)
    nz = w > 1e-9
    k = nz.sum(1, keepdims=True)
    return np.where(nz, 1.0 / k, 0.0)


def load_uci(verify: bool = True) -> pd.DataFrame:
    """Tidy long table: one row per (period, design point) with exact weights,
    raw responses and the workbook's normalised responses (suffix _n)."""
    if verify:
        got = sha256(UCI_XLSX)
        if got != UCI_SHA256:
            raise ValueError(f"UCI workbook checksum mismatch: {got}")
    frames = []
    for per, sheet in PERIOD_SHEETS.items():
        df = pd.read_excel(UCI_XLSX, sheet_name=sheet, header=None, skiprows=2)
        df = df.iloc[:, :19]
        df.columns = ["id"] + FACTORS + RESPONSES + [r + "_n" for r in RESPONSES]
        df = df.dropna(subset=["id"]).astype(float)
        df["id"] = df["id"].astype(int)
        df["period"] = per
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out[[f + "_raw" for f in FACTORS]] = out[FACTORS]
    out[FACTORS] = exact_design_weights(out[FACTORS].to_numpy())
    out["n_components"] = (out[FACTORS] > 0).sum(axis=1)
    return out


def design_matrix(df: pd.DataFrame, period: str) -> tuple[np.ndarray, pd.DataFrame]:
    d = df[df.period == period].sort_values("id")
    return d[FACTORS].to_numpy(), d


# ----------------------------------------------------------------- French library
FRENCH_DIR = RAW / "french"
# concept -> (file, column) ; long-only "concept" portfolios, value-weighted
FRENCH_CONCEPTS = {
    "BP": ("Portfolios_Formed_on_BE-ME.csv", "Hi 20"),
    "ROE": ("Portfolios_Formed_on_OP.csv", "Hi 20"),
    "SP": ("Portfolios_Formed_on_CF-P.csv", "Hi 20"),
    "RET": ("10_Portfolios_Prior_12_2.csv", "Hi PRIOR"),
    "MV": ("Portfolios_Formed_on_ME.csv", "Hi 20"),
    "SR": ("Portfolios_Formed_on_BETA.csv", "Lo 20"),
}


def _read_french_block(path: Path, block: int = 0) -> pd.DataFrame:
    """Read the `block`-th monthly table (0 = first, which is value-weighted monthly)."""
    lines = path.read_text(encoding="latin-1").splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith(",")]
    tables, i = [], None
    for s in starts:
        body = []
        for l in lines[s + 1:]:
            if not l.strip() or not l.strip()[0].isdigit():
                break
            body.append(l)
        tables.append((lines[s], body))
    header, body = tables[block]
    df = pd.read_csv(io.StringIO("\n".join([header] + body)))
    df = df.rename(columns={df.columns[0]: "yyyymm"})
    df.columns = [c.strip() for c in df.columns]
    df = df[df["yyyymm"].astype(str).str.len() == 6]   # monthly rows only
    df["date"] = pd.PeriodIndex(df["yyyymm"].astype(str), freq="M")
    df = df.set_index("date").drop(columns="yyyymm").astype(float)
    df = df.where(df > -99.0)   # missing-data codes
    return df / 100.0


def load_french_concepts(start: str = "1963-07", end: str | None = None) -> pd.DataFrame:
    """Monthly simple returns of the six long-only concept portfolios plus market and risk-free rate."""
    cols = {}
    for k, (fn, col) in FRENCH_CONCEPTS.items():
        cols[k] = _read_french_block(FRENCH_DIR / fn)[col]
    ff = _read_french_block(FRENCH_DIR / "F-F_Research_Data_Factors.csv")
    out = pd.DataFrame(cols)
    out["MKT"] = ff["Mkt-RF"] + ff["RF"]
    out["RF"] = ff["RF"]
    out = out.loc[start:end].dropna()
    return out
