"""Build the Scientific Reports submission (Word is the journal's preferred format; PDFs are exported from Word):

  deliverables/SciRep_submission/
    SciRep_Manuscript.{docx,pdf}                   Article: title <= 20 words, abstract <= 200, main text <= 4,500 (checked)
    SciRep_Supplementary_Information.{docx,pdf}    data, methods, detailed results, robustness, BART diagnostics (S-numbered)
    SciRep_Cover_Letter.docx
  deliverables/SciRep_submission.zip

Usage: python build_scirep.py
"""
from __future__ import annotations

import datetime as dt
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_manuscript import REFS, ROOT, TB, TF, TM, TR, Citer, Manuscript, load, run_items  # noqa: E402
from build_frl import IA_SECTIONS, ia_retitle, run_letter_items  # noqa: E402
from citations import format_reference_nature  # noqa: E402
import text_scirep as SR  # noqa: E402

OUTDIR = ROOT.parent / "deliverables" / "SciRep_submission"
MAIN_LIMIT, ABSTRACT_LIMIT = 4500, 200


# ------------------------------------------------------------------ Supplementary Information
def _si_section_ref(m):
    top, sub = m.group(1), m.group(2)
    if top == "9":
        return "the main text"
    lab = IA_SECTIONS.get(top, top)
    return f"Section {lab}" + (f".{sub}" if sub else "")


SI_TEXT_MAP = [(r"Section (\d)(?:\.(\d+))?\b", _si_section_ref), (r"\bAppendix A\b", "Section G")]


def compose_si(m):
    TR.N = load()
    m.front_matter(f"Supplementary Information for: {SR.TITLE}", [], {}, None, None)
    m.para("This Supplementary Information supports the main article. Section A positions the study against its closest "
           "predecessors, Sections B and C describe the data and the methodology in full, Section D reports the detailed results "
           "and robustness checks, Section E discusses them, Section F lists the limitations and Section G documents the BART "
           "sampler. Supplementary tables and figures are numbered S1, S2, …", indent=False)
    m.h("A. Closest studies", 1)
    m.para("Table ⟨table_lit⟩ summarises the studies closest to the article and how it differs from them.", indent=False)
    TR.table_lit(m)
    m.h("B. Data", 1)
    run_items(m, TM.DATA)
    TR.table_data(m)
    run_items(m, TR.data_fig_items())
    m.h("C. Methodology", 1)
    run_items(m, TM.METHODS)
    m.h("D. Detailed results", 1)
    run_items(m, TR.results_items())
    m.h("E. Further discussion", 1)
    run_items(m, TR.discussion_items())
    m.h("F. Limitations", 1)
    m.bullets(TB.LIMITATIONS)
    m.h("G. BART implementation and diagnostics", 1)
    m.para(TB.APPENDIX_A_INTRO)
    run_items(m, TR.appendix_items())
    nature_references(m)
    return m


# ------------------------------------------------------------------ main article
def compose_main(m, blind=False):
    TR.N = load()
    authors, affils = ([], {}) if blind else (TF.AUTHOR_LIST, TF.AFFILIATIONS)
    m.front_matter(SR.TITLE, authors, affils, SR.abstract(), None, affil_fields=TF.AFFIL_FIELDS)
    run_letter_items(m, SR.main_items())
    run_letter_items(m, SR.methods_items())
    for head, txt in SR.statements(blind):
        m.h(head, 2)
        m.para(txt, indent=False)
    nature_references(m)
    for head, txt in SR.end_statements(blind):
        m.h(head, 2)
        m.para(txt, indent=False)
    return m


def nature_references(m):
    R = {k: (t, d) for k, t, d in REFS}
    m.h("References", 1)
    m.references([format_reference_nature(*R[k]) for k in m.citer.order])


# ------------------------------------------------------------------ checks
def _words(items):
    c = Citer()
    n = 0
    for kind, val in items:
        if kind in ("h1", "h2", "p"):
            txt = re.sub(r"\*|⟨[^⟩]*⟩", lambda mm: "1" if mm.group(0).startswith("⟨") else "", c.convert(val))
            n += len(re.findall(r"\S+", txt))
    return n


def checks():
    TR.N = load()
    main = _words(SR.main_items())
    abst = len(re.findall(r"\S+", SR.abstract()))
    print(f"title {SR.TITLE_WORDS} words (≤20) | abstract {abst} words (≤{ABSTRACT_LIMIT}) | "
          f"main text {main} words (≤{MAIN_LIMIT}) | Methods {_words(SR.methods_items())} words (not counted)")
    assert abst <= ABSTRACT_LIMIT and main <= MAIN_LIMIT
    return main, abst


# ------------------------------------------------------------------ build
def _seeded(seed, prefix="", ia=None, text_map=None, fixed=None):
    c = Citer()
    c.text_map = text_map or []
    c.ia = ia or {}
    c.order = list(seed.order)
    c.figs = {s: f"{prefix}{k + 1}" for k, s in enumerate(seed.fig_seen)}
    c.tabs = {s: f"{prefix}{k + 1}" for k, s in enumerate(seed.tab_seen)}
    c.figs.update(fixed or {})
    return c


def word_to_pdf(docx: Path, pdf: Path):
    ps = (f"$w=New-Object -ComObject Word.Application; $w.Visible=$false; "
          f"$d=$w.Documents.Open('{docx}',$false,$true); $d.ExportAsFixedFormat('{pdf}',17); "
          f"$n=$d.ComputeStatistics(2); $d.Close(0); $w.Quit(); Write-Output $n")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    if r.returncode != 0 or not pdf.exists():
        raise RuntimeError("Word export failed: " + r.stderr[-800:])
    return r.stdout.strip()


def _save(compose, citer, stem, prefix=""):
    m = Manuscript(citer=citer, float_prefix=prefix, retitle=ia_retitle if prefix else None)
    compose(m)
    docx = OUTDIR / f"{stem}.docx"
    m.save(docx)
    pages = word_to_pdf(docx.resolve(), (OUTDIR / f"{stem}.pdf").resolve())
    print(f"saved {stem}.docx and .pdf ({pages} pages)")
    return m.citer


def cover_letter(main_words):
    from docx import Document
    from docx.shared import Pt
    d = Document()
    st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
    corr = [a for a in TF.AUTHOR_LIST if a[3]][0]
    paras = [
        dt.date.today().strftime("%d %B %Y").lstrip("0"),
        "The Editors\nScientific Reports",
        "Dear Editors,",
        f"We submit the manuscript “{SR.TITLE}” for consideration as an Article in Scientific Reports.",
        "Mixture-design decision support systems learn a surface that maps the weights of stock-picking criteria to portfolio "
        "performance and then optimise it. Our study tests whether such learned factor-weight surfaces remain valid in the next "
        "market regime, which is how they are used. Using the public UCI mixture-design data and a reproducible laboratory of 63 "
        "weightings over twelve five-year US regimes, we show that the surfaces are risk models, not return models: rankings by "
        "total and systematic risk persist across regimes, whereas rankings by return, alpha and Sharpe ratio do not. No "
        "surrogate, including Bayesian additive regression trees, transfers better than the raw back-test, and surrogate-chosen "
        "weights reduce volatility but do not beat equal weights in a 58-year walk-forward test, before or after trading costs.",
        "We believe the work suits Scientific Reports because it is a methodologically careful evaluation of machine-learning "
        "decision support in finance, with dependence-aware inference, equivalence tests, negative controls and an independent "
        "validation of the Bayesian sampler. Its main message, that in-sample and within-regime accuracy overstate the value of "
        "such models, is relevant beyond finance to the evaluation of machine-learning surrogates under distribution shift. "
        f"The main text has {main_words:,} words, and the full evidence is in the Supplementary Information.",
        "All data, code, raw predictions and the scripts that rebuild every table and figure are publicly available at "
        f"{TB.REPO_URL} and are archived at Zenodo under the DOI {TB.ZENODO_DOI} (https://doi.org/{TB.ZENODO_DOI}).",
        "The manuscript is original, has not been published, and is not under consideration elsewhere. Both authors approved the "
        "submission, and we declare no competing interests.",
        "Yours sincerely,",
        f"{corr[0]} (corresponding author)\nDepartment of Mathematics, School of Advanced Sciences\nVellore Institute of Technology, "
        f"Vellore, India\n{corr[2]}",
    ]
    for p in paras:
        para = d.add_paragraph()
        lines = p.split("\n")
        for k, line in enumerate(lines):
            run = para.add_run(line)
            if k < len(lines) - 1:
                run.add_break()
    d.save(OUTDIR / "SciRep_Cover_Letter.docx")


def build():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    main_words, _ = checks()
    fixed = {"fig1_study_design": "1 of the main text"}
    # 1. Supplementary Information first: its numbering is needed by the main text
    dry = Manuscript(citer=Citer(), float_prefix="S", retitle=ia_retitle)
    dry.citer.text_map = SI_TEXT_MAP
    dry.citer.figs = dict(fixed)
    compose_si(dry)
    si_seed = dry.citer
    _save(compose_si, _seeded(si_seed, "S", text_map=SI_TEXT_MAP, fixed=fixed), "SciRep_Supplementary_Information", prefix="S")
    si_map = {s: f"S{k + 1}" for k, s in enumerate(si_seed.tab_seen)}
    si_map.update({s: f"S{k + 1}" for k, s in enumerate(si_seed.fig_seen)})
    # 2. main article
    dry = Manuscript(citer=Citer())
    dry.citer.ia = si_map
    compose_main(dry)
    seed = dry.citer
    print("  main text: cited works", len(seed.order), "| unresolved:", sorted(set(seed.unresolved)) or "none")
    _save(compose_main, _seeded(seed, ia=si_map), "SciRep_Manuscript")
    cover_letter(main_words)
    # 3. zip for sending
    zpath = OUTDIR.parent / "SciRep_submission.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUTDIR, OUTDIR.name + "/")
        for f in sorted(OUTDIR.iterdir()):
            if f.suffix in (".docx", ".pdf"):
                z.write(f, f"{OUTDIR.name}/{f.name}")
    print("saved SciRep_Cover_Letter.docx and", zpath.name)


if __name__ == "__main__":
    build()
