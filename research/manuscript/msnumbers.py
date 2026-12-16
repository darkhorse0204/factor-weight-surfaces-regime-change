"""Collect every number quoted in the manuscript from the result files (single source of truth)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, TAB = ROOT / "results", ROOT / "results" / "tables"
RET = ["AnnRet", "ExcRet", "RelWin"]
RISK = ["SysRisk", "TotRisk"]


def f2(x):
    return f"{x:.2f}".replace("-", "−")


def f3(x):
    return f"{x:.3f}".replace("-", "−")


def pval(p):
    if p < 0.001:
        return "< 0.001"
    return f"= {p:.3f}"


def load():
    N = {}
    su = json.loads((RES / "stats_uci.json").read_text())
    sf = json.loads((RES / "stats_fr.json").read_text()) if (RES / "stats_fr.json").exists() else {}
    N["su"], N["sf"] = su, sf
    N["tab"] = TAB
    # ---------------- UCI within
    w = pd.read_csv(TAB / "uci_within_summary.csv", index_col=0)
    N["uci_within"] = w
    N["uci_within_resp"] = pd.read_csv(TAB / "uci_within_q2_by_response.csv", index_col=0)
    # ---------------- UCI transfer
    for k in ["in-sample", "forward", "expanding"]:
        N[f"uci_tr_{k}"] = pd.read_csv(TAB / f"uci_transfer_spearman_{k}.csv", index_col=0)
    N["uci_shape_fwd"] = pd.read_csv(TAB / "uci_transfer_shape_r2_forward.csv", index_col=0)
    N["uci_cov_fwd"] = pd.read_csv(TAB / "uci_transfer_coverage_forward.csv", index_col=0)
    N["uci_dec"] = pd.read_csv(TAB / "uci_decision_percentile.csv", index_col=0)
    N["uci_ctrl"] = pd.read_csv(TAB / "uci_controls_summary.csv", header=[0, 1], index_col=0) \
        if (TAB / "uci_controls_summary.csv").exists() else None
    # ---------------- French
    if (TAB / "fr_transfer_spearman_forward.csv").exists():
        N["fr_tr_fwd"] = pd.read_csv(TAB / "fr_transfer_spearman_forward.csv", index_col=0)
        N["fr_tr_in"] = pd.read_csv(TAB / "fr_transfer_spearman_in-sample.csv", index_col=0)
        N["fr_shape_fwd"] = pd.read_csv(TAB / "fr_transfer_shape_r2_forward.csv", index_col=0)
        N["fr_cov_fwd"] = pd.read_csv(TAB / "fr_transfer_coverage_forward.csv", index_col=0)
        N["fr_dec"] = pd.read_csv(TAB / "fr_decision_percentile.csv", index_col=0)
        N["fr_dec_gain"] = pd.read_csv(TAB / "fr_decision_gain_vs_ew.csv", index_col=0)
    if (TAB / "fr_within_q2.csv").exists():
        N["fr_within_q2"] = pd.read_csv(TAB / "fr_within_q2.csv", index_col=0)
        N["fr_within_sp"] = pd.read_csv(TAB / "fr_within_spearman.csv", index_col=0)
        N["fr_within_cov"] = pd.read_csv(TAB / "fr_within_cov90.csv", index_col=0)
    if (TAB / "fr_rolling_performance.csv").exists():
        N["fr_roll"] = pd.read_csv(TAB / "fr_rolling_performance.csv", index_col=0)
    if (TAB / "fr_persistence_windows.csv").exists():
        N["fr_win"] = pd.read_csv(TAB / "fr_persistence_windows.csv")
    # ---------------- analyses added at revision (scripts/analyze_revision.py)
    if (RES / "stats_rev.json").exists():
        N["rev"] = json.loads((RES / "stats_rev.json").read_text())
        N["rev_costs"] = pd.read_csv(TAB / "rev_costs.csv", index_col=0)
        N["rev_iscore"] = pd.read_csv(TAB / "rev_interval_score.csv", header=[0, 1], index_col=0)
        N["rev_regret"] = pd.read_csv(TAB / "rev_regret.csv", index_col=0)
        for k in ("capped_walkforward", "gbdt_within", "gbdt_transfer"):
            f = TAB / f"rev_{k}.csv"
            if f.exists():
                N[f"rev_{k}"] = pd.read_csv(f)
    if (TAB / "bart_validation_summary.csv").exists():
        N["bart_val"] = pd.read_csv(TAB / "bart_validation_summary.csv", index_col=0)
    if (TAB / "bart_validation_benchmark.csv").exists():
        N["bart_bench"] = pd.read_csv(TAB / "bart_validation_benchmark.csv", header=[0, 1], index_col=0)
    if (TAB / "bart_rhat_all.csv").exists():
        N["rhat_all"] = pd.read_csv(TAB / "bart_rhat_all.csv")
    if (TAB / "bart_rhat.csv").exists():
        N["rhat"] = pd.read_csv(TAB / "bart_rhat.csv")
        N["trees"] = pd.read_csv(TAB / "bart_trees_sensitivity.csv")
    return N
