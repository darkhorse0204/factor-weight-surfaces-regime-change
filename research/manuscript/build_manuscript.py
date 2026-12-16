"""Build the manuscript (.docx, and .tex compiled to PDF) in the style of the template main.tex/main.docx, from text modules + result tables. Every number in tables is read from results/."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import shutil  # noqa: E402

from citations import Citer, format_reference, format_reference_els  # noqa: E402
from docx_builder import Manuscript  # noqa: E402
from latex_builder import LatexManuscript, _esc_plain as latex_escape  # noqa: E402
from msnumbers import load, f2, f3  # noqa: E402
from references import REFS  # noqa: E402
import text_front as TF  # noqa: E402
import text_methods as TM  # noqa: E402
import text_back as TB  # noqa: E402
import text_results as TR  # noqa: E402

FIG = ROOT / "figures"
TAB = ROOT / "results" / "tables"
OUT = ROOT.parent / "deliverables" / "E_Revised_Manuscript.docx"
OUT_PDF = ROOT.parent / "deliverables" / "E_Revised_Manuscript.pdf"
OUT_TEX = ROOT.parent / "deliverables" / "E_Revised_Manuscript_LaTeX" / "main.tex"

ML = {"Mean": "Mean (null)", "Persistence": "Persistence (no model)", "Scheffe-L": "Scheffé linear",
      "Scheffe-Q": "Scheffé quadratic", "Scheffe-SC-Ridge": "Scheffé special cubic (ridge)", "RF": "Random forest",
      "SVR": "SVR", "ANN": "Neural network", "GP": "Gaussian process", "BART": "BART", "EW": "Equal weight (1/N)"}
RL = {"AnnRet": "Ann. return", "ExcRet": "Excess ret.", "SysRisk": "Syst. risk", "TotRisk": "Total risk",
      "AbsWin": "Abs. win", "RelWin": "Rel. win", "Sharpe": "Sharpe", "RetRisk": "Return/risk"}


def run_items(m, items):
    for kind, val in items:
        if kind == "p":
            m.para(val)
        elif kind == "eq":
            m.eq(val)
        elif kind == "h2":
            m.h(val, 2)
        elif kind == "h3":
            m.h(val, 3)
        elif kind == "bullets":
            m.bullets(val)
        elif kind == "fig":
            path, cap = val
            m.figure(FIG / path, cap)
        elif kind == "table":
            val(m)


def compose(m, blind=False):
    """The manuscript, in order. `m` is a docx_builder.Manuscript or a latex_builder.LatexManuscript.
    blind=True gives the anonymised version for double-blind review (no authors, contributions or personal repository link)."""
    N = load()
    TR.N = N
    fm = dict(highlights=TF.HIGHLIGHTS, journal=TF.JOURNAL, affil_fields=TF.AFFIL_FIELDS)
    if blind:
        m.front_matter(TF.TITLE, [], {}, TR.abstract(), TF.KEYWORDS, **fm)
    else:
        m.front_matter(TF.TITLE, TF.AUTHOR_LIST, TF.AFFILIATIONS, TR.abstract(), TF.KEYWORDS, **fm)

    m.h("1. Introduction", 1)
    for p in TF.INTRO:
        m.para(p)
    m.para(TR.findings_preview())
    m.para("Section 2 reviews related work and Section 3 states the hypotheses. Section 4 describes the data, Section 5 the models and "
           "evaluation protocols, and Section 6 the results. Section 7 discusses implications, Section 8 limitations, and Section 9 "
           "concludes with directions for future research.")

    m.h("2. Background and related work", 1)
    for k, (head, paras) in enumerate(TF.RELATED.items(), start=1):
        m.h(f"2.{k} {head}", 2)
        for p in paras:
            m.para(p)
    m.para("Table ⟨table_lit⟩ positions the present study against its closest predecessors.")
    TR.table_lit(m)

    m.h("3. Research gap and hypotheses", 1)
    m.para(TR.GAP)
    m.bullets(TF.HYPOTHESES)

    m.h("4. Data", 1)
    run_items(m, TM.DATA)
    TR.table_data(m)
    run_items(m, TR.data_fig_items())

    m.h("5. Methodology", 1)
    m.figure(FIG / "fig1_study_design.png", TR.CAP_FIG1, width_in=6.3)
    run_items(m, TM.METHODS)

    m.h("6. Results", 1)
    run_items(m, TR.results_items())

    m.h("7. Discussion", 1)
    run_items(m, TR.discussion_items())

    m.h("8. Limitations and threats to validity", 1)
    m.bullets(TB.LIMITATIONS)

    m.h("9. Conclusions and future research", 1)
    for p in TR.conclusion():
        m.para(p)
    m.para("Future research could pursue the following directions:")
    m.bullets(TB.FUTURE)

    # Elsevier declaration headings (unnumbered), before the appendix and the references as in elsarticle-template-num.tex
    decl = [] if blind else [("CRediT authorship contribution statement", TB.CREDIT)]
    decl += [("Declaration of competing interest", TB.COMPETING), ("Funding", TB.FUNDING),
             ("Data availability", TB.DATA_AVAIL), ("Code availability", TB.CODE_AVAIL_BLIND if blind else TB.CODE_AVAIL)]
    for head, txt in decl:
        m.h(head, 1)
        m.para(txt, indent=False)

    m.appendix()
    m.h("Appendix A. BART implementation and diagnostics", 1)
    m.para(TB.APPENDIX_A_INTRO)
    run_items(m, TR.appendix_items())

    refs = {k: (t, d) for k, t, d in REFS}
    order = list(m.citer.order)
    if isinstance(m, LatexManuscript):
        m.references([(k, format_reference_els(*refs[k], latex=True, esc=latex_escape)) for k in order])
    else:
        m.h("References", 1)
        m.references([format_reference_els(*refs[k], latex=False) for k in order])
    return m


def citation_order(blind=False):
    """Dry run: number references, figures and tables by first appearance in the whole document (appendix included)."""
    dry = LatexManuscript()
    compose(dry, blind)
    return dry.citer


def build(blind=False):
    out_docx = OUT.with_name(OUT.stem + "_blinded.docx") if blind else OUT
    out_pdf = OUT_PDF.with_name(OUT_PDF.stem + "_blinded.pdf") if blind else OUT_PDF
    out_tex = OUT_TEX.parent.with_name(OUT_TEX.parent.name + "_blinded") / "main.tex" if blind else OUT_TEX
    seed = citation_order(blind)
    seed.figs = {stem: k + 1 for k, stem in enumerate(seed.fig_seen)}
    seed.tabs = {key: k + 1 for k, key in enumerate(seed.tab_seen)}
    # Word version (template: main.docx)
    cw = Citer(); cw.order = list(seed.order); cw.figs = dict(seed.figs); cw.tabs = dict(seed.tabs)
    m = Manuscript(citer=cw)
    compose(m, blind)
    OUT.parent.mkdir(exist_ok=True)
    m.save(out_docx)
    print("saved", out_docx)
    # LaTeX/PDF version (template: main.tex)
    cl = Citer(); cl.order = list(seed.order); cl.figs = dict(seed.figs); cl.tabs = dict(seed.tabs)
    lm = LatexManuscript(citer=cl)
    compose(lm, blind)
    pdf, warn = lm.save(out_tex)
    shutil.copy2(pdf, out_pdf)
    for ext in (".aux", ".log", ".out", ".spl"):
        out_tex.with_suffix(ext).unlink(missing_ok=True)
    print("saved", out_tex, "and", out_pdf)
    for w in warn:
        print("  latex:", w)
    return seed


def citation_check(citer):
    keys = [k for k, _, _ in REFS]
    missing = [k for k in keys if k not in citer.order]
    print("References never cited:", missing or "none")
    print("Author-year citations left unconverted:", sorted(set(citer.unresolved)) or "none")


if __name__ == "__main__":
    citation_check(build(blind="--blind" in sys.argv))
