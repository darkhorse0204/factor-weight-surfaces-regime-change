"""Publication figures (PNG 300 dpi + PDF) -> figures/.  Usage: python scripts/make_figures.py [names...]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wss.data import FACTOR_LABELS, FACTORS, PERIODS, RESPONSE_LABELS, RESPONSES, load_uci  # noqa: E402

RES, TAB, FIG = ROOT / "results", ROOT / "results" / "tables", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# validated palette (dataviz reference instance; first three slots pass all-pairs CVD checks)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e3e3e3", "#9c9c9c"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f5f9fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", "#efefef", "#f08a8a", "#c42f30"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2,
    "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
    "figure.dpi": 150, "legend.frameon": False,
})
SHORT = {"AnnRet": "Annual return", "ExcRet": "Excess return (α)", "SysRisk": "Systematic risk (β)",
         "TotRisk": "Total risk (σ)", "AbsWin": "Absolute win rate", "RelWin": "Relative win rate",
         "Sharpe": "Sharpe ratio"}
MODEL_LABEL = {"Scheffe-L": "Scheffé linear", "Scheffe-Q": "Scheffé quadratic", "Scheffe-SC-Ridge": "Scheffé sp. cubic (ridge)",
               "RF": "Random forest", "SVR": "SVR", "ANN": "Neural network", "GP": "Gaussian process", "BART": "BART",
               "Mean": "Mean (null)", "Persistence": "Persistence"}


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ Fig. 1 study design
def fig_design():
    """Plain schematic: square boxes, thin rules, left-aligned text with a fixed inner margin (checked after drawing)."""
    from matplotlib.patches import Rectangle
    W_IN, H_IN = 5.4, 2.78              # drawn at the journal text width, so text prints at its nominal size
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN * 10)          # 1 unit = 0.1 inch
    ax.set_ylim(0, H_IN * 10)
    ax.axis("off")
    LINE, BAND, PAD, FS_T, FS_B = "#333333", "#ececec", 0.9, 7.4, 7.0
    texts = []                          # (text artist, (x0, y0, x1, y1) of its box)

    def panel(x, y, w, h, title, body):
        """Box with a grey title band; records its text for the padding check."""
        band = 2.4
        ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=LINE, lw=0.7))
        ax.add_patch(Rectangle((x, y + h - band), w, band, fc=BAND, ec=LINE, lw=0.7))
        t = ax.text(x + PAD, y + h - band / 2, title, ha="left", va="center", fontsize=FS_T, weight="bold", color=INK)
        b = ax.text(x + PAD, y + h - band - PAD, body, ha="left", va="top", fontsize=FS_B, color=INK, linespacing=1.4)
        texts.append((t, (x, y + h - band, x + w, y + h)))
        texts.append((b, (x, y, x + w, y + h - band)))

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=LINE, lw=0.7,
                                                         shrinkA=0, shrinkB=0, mutation_scale=7))

    # top row: the pipeline
    top = [("1  Mixture design", "6 stock-picking\nconcepts; weights\nw on the simplex;\nsimplex-centroid\ndesign, 63 points"),
           ("2  Back-tests", "US stocks\nUCI: 1990–2010,\n4 regimes\nFrench: 1963–2023,\n12 regimes"),
           ("3  Surrogate f(w)", "Scheffé L, Q,\nSC-ridge; RF, SVR,\nneural network,\nGP, BART;\nnested tuning"),
           ("4  Decision", "w* = argmax f̂(w)\nfor return, α, win\nrate, return/risk\nor minimum risk;\ncompared with 1/N")]
    gap, by, bh = 1.6, 16.0, 11.5
    x0 = 0.2
    bw = (W_IN * 10 - 2 * x0 - 3 * gap) / 4
    for k, (t, b) in enumerate(top):
        x = x0 + k * (bw + gap)
        panel(x, by, bw, bh, t, b)
        if k < 3:
            arrow(x + bw + 0.15, by + bh / 2, x + bw + gap - 0.15, by + bh / 2)

    # link from the surrogate to the evaluation panel
    py, ph = 0.3, 11.2
    xs = x0 + 2 * (bw + gap) + bw / 2
    arrow(xs, by - 0.2, xs, py + ph + 0.2)
    ax.text(xs + 0.8, (by + py + ph) / 2, "evaluated by four protocols", ha="left", va="center", fontsize=FS_B, color=INK2,
            style="italic")

    # bottom row: one ruled panel with four cells
    prot = [("E1  Within-regime", "repeated 4 × 5-fold\nCV in one regime:\ninterpolation to\nuntried weightings"),
            ("E2  Cross-regime", "fit in regime τ,\npredict regime τ + 1:\nrank ρ, shape R²,\ninterval coverage"),
            ("E3  Uncertainty", "coverage of 90%\nintervals, interval\nscore, within and\nacross regimes"),
            ("E4  Decisions", "percentile, regret,\ngain vs. 1/N;\nwalk-forward\n1968–2026, gross\nand net of costs")]
    cw = (W_IN * 10 - 2 * x0) / 4
    for k, (t, b) in enumerate(prot):
        panel(x0 + k * cw, py, cw, ph, t, b)

    # padding check: every text block must sit inside its box with at least 0.8 * PAD to spare
    fig.canvas.draw()
    inv = ax.transData.inverted()
    for art, (bx0, by0, bx1, by1) in texts:
        (tx0, ty0), (tx1, ty1) = inv.transform(art.get_window_extent())
        margin = min(tx0 - bx0, bx1 - tx1, ty0 - by0, by1 - ty1)
        assert margin >= 0.3 if art.get_weight() == "bold" else margin >= 0.8 * PAD, (art.get_text()[:30], round(margin, 2))
    save(fig, "fig1_study_design")


# ------------------------------------------------------------------ Fig. 2 observed rank persistence (UCI)
def fig_rank_matrices():
    df = load_uci()
    obs = df[df.period != "ALL"]
    from scipy.stats import spearmanr
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 4.3))
    for k, (ax, r) in enumerate(zip(axes.ravel(), RESPONSES)):
        M = np.array([obs[obs.period == p].sort_values("id")[r].to_numpy() for p in PERIODS])
        R = spearmanr(M.T)[0]
        Rm = np.ma.masked_where(np.eye(4, dtype=bool), R)
        cmap = DIV.copy()
        cmap.set_bad("#f7f7f7")
        im = ax.imshow(Rm, cmap=cmap, vmin=-1, vmax=1)
        for i in range(4):
            for j in range(4):
                if i != j:
                    ax.text(j, i, f"{R[i, j]:+.2f}".replace("-", "−"), ha="center", va="center",
                            fontsize=6.8, color="white" if abs(R[i, j]) > 0.6 else INK)
        ax.set_xticks(range(4), PERIODS)
        ax.set_yticks(range(4), PERIODS if k % 3 == 0 else [])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(SHORT[r], fontsize=8)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.03)
    cb.set_label("Spearman ρ between periods\n(over the 63 weight vectors)", fontsize=7)
    cb.ax.tick_params(labelsize=6.8)
    save(fig, "fig3_uci_rank_persistence")


MODELS9 = ["Scheffe-L", "Scheffe-Q", "Scheffe-SC-Ridge", "RF", "SVR", "ANN", "GP", "BART"]
FR_RESP = ["AnnRet", "ExcRet", "SysRisk", "TotRisk", "AbsWin", "RelWin", "Sharpe"]


def _heat(ax, M, rows, cols, vmin=-1, vmax=1, cmap=None, fmt="{:+.2f}", title=None):
    cmap = cmap or DIV
    im = ax.imshow(np.clip(M, vmin, vmax), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, fmt.format(v).replace("-", "−"), ha="center", va="center", fontsize=6.6,
                    color="white" if abs((v - (vmin + vmax) / 2) / (vmax - vmin)) > 0.33 else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title)
    return im


# ------------------------------------------------------------------ Fig. 3 within-regime Q2
def fig_within():
    U = pd.read_csv(TAB / "uci_within_q2_by_response.csv", index_col=0).loc[MODELS9, RESPONSES]
    F = pd.read_csv(TAB / "fr_within_q2.csv", index_col=0).loc[MODELS9, FR_RESP]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [6, 7]})
    _heat(axes[0], U.to_numpy(), [MODEL_LABEL[m] for m in MODELS9], [SHORT[r] for r in RESPONSES],
          title="(a) UCI: mean over 4 periods")
    im = _heat(axes[1], F.to_numpy(), [], [SHORT[r] for r in FR_RESP], title="(b) French laboratory: mean over 12 regimes")
    axes[1].set_yticks([])
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_label("Out-of-fold Q² (values < −1 shown at −1)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    save(fig, "fig2_within_regime_q2")


# ------------------------------------------------------------------ Fig. 4 accuracy ladder
def fig_ladder():
    def panel(ax, resp, ins, cv, fwd, pers, title):
        x = np.arange(len(resp))
        wdt = 0.26
        ax.bar(x - wdt, ins, wdt, color=C1, label="In-sample fit")
        ax.bar(x, cv, wdt, color=C2, label="Within-regime CV")
        ax.bar(x + wdt, fwd, wdt, color=C3, label="Next regime (transfer)")
        ax.scatter(x + wdt, pers, marker="D", s=14, color=INK, zorder=3, label="Next regime, persistence (no model)")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xticks(x, [SHORT[r] for r in resp], rotation=30, ha="right")
        ax.set_ylim(-0.4, 1.05)
        ax.set_ylabel("Spearman ρ (BART vs. realised)")
        ax.set_title(title)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)

    ins = pd.read_csv(TAB / "uci_transfer_spearman_in-sample.csv", index_col=0)
    fwd = pd.read_csv(TAB / "uci_transfer_spearman_forward.csv", index_col=0)
    cv = pd.read_csv(TAB / "uci_within_by_task.csv")
    cv = cv[cv.period.isin(PERIODS) & (cv.model == "BART")].groupby("response").spearman.mean()
    fins = pd.read_csv(TAB / "fr_transfer_spearman_in-sample.csv", index_col=0)
    ffwd = pd.read_csv(TAB / "fr_transfer_spearman_forward.csv", index_col=0)
    fcv = pd.read_csv(TAB / "fr_within_spearman.csv", index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [6, 7]}, sharey=True)
    panel(axes[0], RESPONSES, ins.loc["BART", RESPONSES], cv[RESPONSES], fwd.loc["BART", RESPONSES],
          fwd.loc["Persistence", RESPONSES], "(a) UCI (3 forward transitions)")
    panel(axes[1], FR_RESP, fins.loc["BART", FR_RESP], fcv.loc["BART", FR_RESP], ffwd.loc["BART", FR_RESP],
          ffwd.loc["Persistence", FR_RESP], "(b) French laboratory (11 forward transitions)")
    axes[1].set_ylabel("")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
    save(fig, "fig4_accuracy_ladder")


# ------------------------------------------------------------------ Fig. 5 French persistence over time
def fig_fr_persistence():
    T = pd.read_csv(TAB / "fr_transfer_all.csv")
    bl = pd.read_csv(RES / "fr_blocks.csv").set_index("block")
    P = T[(T.kind == "forward") & (T.model == "Persistence")]
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    series = [("TotRisk", C1, "o"), ("SysRisk", C3, "s"), ("Sharpe", C2, "^"), ("AnnRet", INK2, "v")]
    for r, c, mk in series:
        g = P[P.response == r].sort_values("target")
        x = [int(bl.loc[t, "start"][:4]) for t in g.target]
        ax.plot(x, g.spearman, color=c, lw=1.6, marker=mk, ms=4.5, label=SHORT[r])
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_ylim(-1, 1)
    ax.set_xlim(1966, 2021)
    ax.set_ylabel("Spearman ρ, regime t vs. t+1")
    ax.set_xlabel("First year of the target regime")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(loc="lower left", ncol=4, fontsize=6.8)
    save(fig, "fig5_fr_rank_persistence")


# ------------------------------------------------------------------ Fig. 6 interval coverage
def fig_coverage():
    rows = []
    uw = pd.read_csv(TAB / "uci_within_by_task.csv")
    uw = uw[uw.period.isin(PERIODS)]
    ut = pd.read_csv(TAB / "uci_transfer_all.csv")
    fw = pd.read_csv(TAB / "fr_within_by_task.csv")
    ft = pd.read_csv(TAB / "fr_transfer_all.csv")
    for m in ["BART", "GP", "Scheffe-Q", "Scheffe-L"]:
        rows.append(("UCI", m, uw[uw.model == m].cov90.mean(),
                     ut[(ut.model == m) & (ut.train.isin(["P1", "P2", "P3"])) & (ut.target.isin(["P2", "P3", "P4"]))
                        & (ut.train.str[1].astype(int) + 1 == ut.target.str[1].astype(int))].coverage90.mean()))
        rows.append(("French", m, fw[fw.model == m].cov90.mean(), ft[(ft.kind == "forward") & (ft.model == m)].coverage90.mean()))
    D = pd.DataFrame(rows, columns=["data", "model", "within", "across"])
    D.to_csv(TAB / "coverage_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    labels = [f"{MODEL_LABEL[m]} · {d}" for d, m in zip(D.data, D.model)]
    y = np.arange(len(D))[::-1]
    ax.hlines(y, D.across, D.within, color=GRID, lw=2)
    ax.scatter(D.within, y, color=C1, s=28, zorder=3, label="Within regime (cross-validation)")
    ax.scatter(D.across, y, color=C2, s=28, marker="s", zorder=3, label="Next regime")
    ax.axvline(0.9, color=INK, lw=0.8, ls="--")
    ax.text(0.9, len(D) - 0.3, " nominal 90%", fontsize=7, va="bottom")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Empirical coverage of 90% predictive intervals (mean over indicators)")
    ax.legend(loc="lower left", fontsize=6.8)
    ax.grid(axis="x", color=GRID, lw=0.5)
    save(fig, "fig6_interval_coverage")


# ------------------------------------------------------------------ Fig. 7 decisions
def fig_decisions():
    D = pd.read_csv(TAB / "fr_decisions.csv")
    models = ["EW", "Persistence", "Scheffe-Q", "GP", "BART", "ANN"]
    objs = ["AnnRet", "ExcRet", "RelWin", "RetRisk", "TotRisk", "SysRisk"]
    olab = {"AnnRet": "max annual\nreturn", "ExcRet": "max alpha\n", "RelWin": "max relative\nwin rate",
            "RetRisk": "max return\nper unit risk", "TotRisk": "min total\nrisk", "SysRisk": "min beta\n"}
    fig, axes = plt.subplots(1, 6, figsize=(7.2, 2.6), sharey=True)
    for ax, o in zip(axes, objs):
        for k, m in enumerate(models):
            v = D[(D.objective == o) & (D.model == m)].percentile.to_numpy()
            jitter = np.linspace(-0.18, 0.18, v.size)
            col = INK if m == "EW" else (C1 if m in ("BART", "GP") else NEUTRAL)
            ax.scatter(v, np.full(v.size, k) + jitter, s=6, color=col, alpha=0.55, lw=0)
            ax.scatter([v.mean()], [k], s=30, color=col, marker="|", lw=2)
        ax.axvline(0.5, color=INK2, lw=0.5, ls=":")
        ax.set_xlim(0, 1.02)
        ax.set_title(olab[o], fontsize=7.2)
        ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"])
        ax.grid(axis="x", color=GRID, lw=0.4)
    axes[0].set_yticks(range(len(models)), [MODEL_LABEL.get(m, "Equal weight (1/N)") if m != "EW" else "Equal weight (1/N)" for m in models])
    axes[0].invert_yaxis()
    fig.supxlabel("Realised percentile of the chosen weighting in the next regime (1 = best of 63; bar = mean)", fontsize=7.5, y=-0.04)
    save(fig, "fig7_fr_decisions")


# ------------------------------------------------------------------ Fig. 8 walk-forward wealth
def fig_walkforward():
    R = pd.read_csv(RES / "fr_rolling_returns.csv", index_col=0)
    idx = pd.PeriodIndex(R.index, freq="M").to_timestamp()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, names, title in [
        (axes[0], [("EW", INK, "Equal weight"), ("BART-Sharpe", C2, "BART max-Sharpe"),
                   ("MV-MaxSharpe", C3, "Mean–variance max-Sharpe"), ("BestDesign-Sharpe", C1, "Best design point")],
         "(a) Return-seeking weight choices"),
        (axes[1], [("EW", INK, "Equal weight"), ("BART-MinRisk", C2, "BART min-risk"),
                   ("MV-MinVar", C3, "Minimum variance"), ("BestDesign-MinRisk", C1, "Best design point")],
         "(b) Risk-reducing weight choices")]:
        for s, c, lab in names:
            w = np.cumprod(1 + R[s].to_numpy())
            ax.plot(idx, np.log10(w), color=c, lw=1.2 if s != "EW" else 1.6, label=lab)
        ax.set_title(title)
        ax.set_ylabel("log₁₀ wealth (start = 1)")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.legend(fontsize=6.5, loc="upper left")
    save(fig, "fig8_walkforward_wealth")


# ------------------------------------------------------------------ Fig. 9 Scheffe blending effects by period
def fig_scheffe():
    P = pd.read_csv(RES / "uci_cross_pred.csv")
    P = P[(P.model == "Scheffe-L") & P.train.isin(PERIODS)].drop_duplicates(["train", "response"])
    ramp = {"P1": "#84b9f3", "P2": "#338ced", "P3": "#1b64be", "P4": "#0e3d7e"}
    marks = {"P1": "o", "P2": "s", "P3": "^", "P4": "D"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, r, unit in [(axes[0], "AnnRet", "annual return"), (axes[1], "TotRisk", "total risk")]:
        g = P[P.response == r].set_index("train")
        for per in PERIODS:
            b = g.loc[per, [f"coef_{f}" for f in FACTORS]].to_numpy(float)
            eff = b - b.mean()
            ax.scatter(eff, range(6), color=ramp[per], marker=marks[per], s=22, label=per, zorder=3)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_yticks(range(6), [FACTOR_LABELS[f] for f in FACTORS])
        ax.invert_yaxis()
        ax.set_xlabel(f"Blending effect on {unit}\n(Scheffé coefficient minus mean coefficient)")
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    axes[1].legend(title="Period", fontsize=6.8, title_fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, "fig9_scheffe_effects")



# ================================================================== additional figures
FR_CONCEPT = {"BP": "Book-to-price (B/P)", "ROE": "Profitability (ROE)", "SP": "Cash-flow-to-price (S/P)",
              "RET": "Momentum (RET)", "MV": "Large size (MV)", "SR": "Low beta (SR)"}


def _ramp(n, lo="#b6d5f8", hi="#0e3d7e"):
    cm = LinearSegmentedColormap.from_list("r", [lo, "#338ced", hi])
    return [cm(i / max(n - 1, 1)) for i in range(n)]


def fig_regimes():
    """Where the 63 weightings sit in risk-return space in each regime."""
    U = load_uci()
    F = pd.read_csv(RES / "fr_blocks_data.csv")
    B = pd.read_csv(RES / "fr_blocks.csv").set_index("block")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, df, key, groups, lab in [
            (axes[0], U, "period", PERIODS, {p: p for p in PERIODS}),
            (axes[1], F, "block", list(B.index), {b: B.loc[b, "start"][:4] for b in B.index})]:
        cols = _ramp(len(groups))
        for g, c in zip(groups, cols):
            d = df[df[key] == g]
            ax.scatter(d.TotRisk, d.AnnRet, s=7, color=c, alpha=0.85, lw=0, label=lab[g])
            ew = d[(d[FACTORS] > 0).all(axis=1)]
            ax.scatter(ew.TotRisk, ew.AnnRet, s=26, facecolor=c, edgecolor=INK, lw=0.8, zorder=4)
        ax.set_xlabel("Total risk (σ of quarterly returns)")
        ax.grid(color=GRID, lw=0.5)
        ax.axhline(0, color=INK2, lw=0.5)
    axes[0].set_ylabel("Annual return")
    axes[0].set_title("(a) UCI: 63 weightings in each period")
    axes[1].set_title("(b) French laboratory: 63 weightings in each regime")
    axes[0].legend(title="Period", fontsize=6.5, title_fontsize=7, loc="upper right", markerscale=1.8)
    axes[1].legend(title="Regime start", fontsize=6.2, title_fontsize=7, ncol=2, loc="upper left",
                   bbox_to_anchor=(1.01, 1.0), markerscale=1.8)
    save(fig, "fig_regimes_risk_return")


def fig_cd():
    """Critical-difference diagram (Demsar 2006) for the 24 UCI within-regime tasks."""
    S = json.loads((RES / "stats_uci.json").read_text())["within_friedman"]
    r = pd.Series(S["avg_rank"]).sort_values()
    cd = S["cd"]
    k = len(r)
    fig, ax = plt.subplots(figsize=(7.0, 1.9))
    ax.set_xlim(0.6, k + 0.4)
    ax.set_ylim(-2.2, 1.45)
    ax.axis("off")
    ax.hlines(0, 1, k, color=INK, lw=0.8)
    for t in range(1, k + 1):
        ax.vlines(t, 0, 0.12, color=INK, lw=0.8)
        ax.text(t, 0.22, str(t), ha="center", va="bottom", fontsize=7.5)
    ax.text((1 + k) / 2, 0.75, "Average rank over 24 tasks (1 = best)", ha="center", fontsize=7.5, color=INK2)
    # CD bar
    ax.hlines(1.15, 1, 1 + cd, color=INK, lw=1.2)
    ax.vlines([1, 1 + cd], 1.08, 1.22, color=INK, lw=1.2)
    ax.text(1 + cd / 2, 1.27, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7)
    half = int(np.ceil(k / 2))
    for i, (m, v) in enumerate(r.items()):
        left = i < half
        y = -0.45 - 0.42 * (i if left else (k - 1 - i))
        xt = 0.75 if left else k + 0.25
        ax.plot([v, v, xt], [0, y, y], color=INK2, lw=0.7)
        ax.plot(v, 0, "o", ms=3.5, color=C1 if m == "BART" else (C2 if m == "ANN" else INK2), zorder=3)
        ax.text(xt + (-0.05 if left else 0.05), y, f"{MODEL_LABEL[m]}  {v:.2f}" if not left else f"{v:.2f}  {MODEL_LABEL[m]}",
                ha="right" if left else "left", va="center", fontsize=7.2)
    # cliques: maximal runs of models whose rank range < CD
    vals = r.to_numpy()
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for n, (a, b) in enumerate(cliques):
        yy = -0.18 - 0.12 * n
        ax.hlines(yy, vals[a] - 0.05, vals[b] + 0.05, color=C3, lw=2.2)
    save(fig, "fig_critical_difference")


def _pct(x):
    return (pd.Series(x).rank(method="average").to_numpy() - 0.5) / len(x)


def fig_transfer_scatter():
    """Predicted (from regime t) vs realised (regime t+1) percentile, pooled over 11 French transitions."""
    P = pd.read_csv(RES / "fr_cross_pred.csv")
    D = pd.read_csv(RES / "fr_blocks_data.csv")
    blocks = sorted(D.block.unique())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    out = {}
    for ax, r in zip(axes, ["AnnRet", "Sharpe", "TotRisk"]):
        xs, ys, rhos = [], [], []
        for a, b in zip(blocks[:-1], blocks[1:]):
            p = P[(P.model == "BART") & (P.train == a) & (P.response == r)].sort_values("id")
            y = D[D.block == b].sort_values("id")
            x, yy = _pct(p.pred.to_numpy()), _pct(y[r].to_numpy())
            xs.append(x); ys.append(yy)
            rhos.append(pd.Series(p.pred.to_numpy()).corr(pd.Series(y[r].to_numpy()), method="spearman"))
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        ax.scatter(xs, ys, s=5, color=C1, alpha=0.35, lw=0)
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls="--")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(f"{SHORT[r]}\nmean ρ = {np.mean(rhos):.2f}".replace("-", "−"))
        ax.grid(color=GRID, lw=0.5)
        out[r] = float(np.mean(rhos))
    axes[0].set_ylabel("Realised percentile, regime τ + 1")
    fig.supxlabel("Percentile predicted by BART fitted in regime τ (63 weightings × 11 transitions)", fontsize=8, y=0.02)
    save(fig, "fig_transfer_scatter")
    print("mean rho", out)


def fig_wf_weights():
    """Concept weights chosen every July by the BART walk-forward rules."""
    W = pd.read_csv(RES / "fr_rolling_weights.csv")
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True)
    for ax, s, title in [(axes[0], "BART-Sharpe", "(a) BART max-Sharpe"), (axes[1], "BART-MinRisk", "(b) BART min-risk")]:
        d = W[W.strategy == s].set_index("date")[FACTORS]
        years = [int(t[:4]) for t in d.index]
        im = ax.imshow(d.T.to_numpy(), aspect="auto", cmap=SEQ, vmin=0, vmax=1, interpolation="nearest",
                       extent=[years[0] - 0.5, years[-1] + 0.5, 5.5, -0.5])
        ax.set_yticks(range(6), [FR_CONCEPT[f] for f in FACTORS], fontsize=6.8)
        ax.set_title(title, loc="left")
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[1].set_xlabel("Rebalancing year (July)")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label("Weight", fontsize=7)
    cb.outline.set_visible(False)
    save(fig, "fig_walkforward_weights")


def fig_wf_risk():
    """Rolling 60-month volatility ratio and Sharpe-ratio difference relative to equal weights."""
    R = pd.read_csv(RES / "fr_rolling_returns.csv", index_col=0)
    idx = pd.PeriodIndex(R.index, freq="M").to_timestamp()
    rf = R["RF"].to_numpy()
    ex = {s: pd.Series(R[s].to_numpy() - rf, index=idx) for s in R.columns}
    vol = {s: ex[s].rolling(60).std() for s in ex}
    shp = {s: ex[s].rolling(60).mean() / vol[s] * np.sqrt(12) for s in ex}
    series = [("BART-Sharpe", C2, "BART max-Sharpe"), ("BART-MinRisk", C1, "BART min-risk"),
              ("MV-MinVar", C3, "Minimum variance")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for s, c, lab in series:
        axes[0].plot(idx, vol[s] / vol["EW"], color=c, lw=1.0, label=lab)
        axes[1].plot(idx, shp[s] - shp["EW"], color=c, lw=1.0)
    axes[0].axhline(1, color=INK, lw=1.0)
    axes[1].axhline(0, color=INK, lw=1.0)
    axes[0].set_ylabel("Volatility ÷ EW volatility")
    axes[0].set_title("(a) Rolling 60-month volatility ratio")
    axes[1].set_ylabel("Sharpe ratio − EW Sharpe ratio")
    axes[1].set_title("(b) Rolling 60-month Sharpe-ratio difference")
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07),
               fontsize=7.2)
    share = {s: float(((vol[s] / vol["EW"]).dropna() < 1).mean()) for s, _, _ in series}
    pos = {s: float(((shp[s] - shp["EW"]).dropna() > 0).mean()) for s, _, _ in series}
    save(fig, "fig_walkforward_risk")
    print("share of 60m windows with lower vol than EW", share)
    print("share of 60m windows with higher Sharpe than EW", pos)

FIGS = {"design": fig_design, "rankmat": fig_rank_matrices, "within": fig_within, "ladder": fig_ladder,
        "frpersist": fig_fr_persistence, "coverage": fig_coverage, "decisions": fig_decisions,
        "walkforward": fig_walkforward, "scheffe": fig_scheffe,
        "regimes": fig_regimes, "cd": fig_cd, "transfer": fig_transfer_scatter, "wfweights": fig_wf_weights,
        "wfrisk": fig_wf_risk}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
