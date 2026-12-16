"""Bridge from the analysis package to manuscript tables (descriptive statistics of the UCI data)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wss.data import FACTORS, PERIODS, load_uci  # noqa: E402,F401

DEFS = {
    "AnnRet": ("Annual return", "Annualised return of the portfolio over the period"),
    "ExcRet": ("Excess return", "Return in excess of the market-model expectation (CAPM-type alpha)"),
    "SysRisk": ("Systematic risk", "Market beta of the portfolio"),
    "TotRisk": ("Total risk", "Standard deviation of holding-period returns"),
    "AbsWin": ("Absolute win rate", "Share of holding periods with positive return"),
    "RelWin": ("Relative win rate", "Share of holding periods with return above the market"),
}


def uci_summary():
    df = load_uci()
    rows = []
    for r, (name, d) in DEFS.items():
        row = [name, d]
        for p in PERIODS:
            x = df[df.period == p][r]
            row.append(f"{x.mean():.3f} ({x.std():.3f})".replace("-", "−"))
        rows.append(row)
    return rows


def uci_frame():
    return load_uci()
