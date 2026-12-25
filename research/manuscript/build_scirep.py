"""Build the Scientific Reports submission as a self-contained Article (no Supplementary Information). Word is the journal's
preferred format; the PDF is exported from Word.

  deliverables/SciRep_submission/
    SciRep_Manuscript.{docx,pdf}   title <= 20 words, abstract <= 200, Introduction + Results + Discussion <= 4,500 (checked);
                                   Methods (no word limit) carry the full data, methodology and BART documentation
    SciRep_Cover_Letter.docx
  deliverables/SciRep_submission.zip

Usage: python build_scirep.py
"""
from __future__ import annotations

import datetime as dt
import re
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_manuscript import FIG, REFS, ROOT, TB, TF, TR, Citer, Manuscript, load  # noqa: E402
from citations import format_reference_nature  # noqa: E402
import text_scirep as SR  # noqa: E402

OUTDIR = ROOT.parent / "deliverables" / "SciRep_submission"
MAIN_LIMIT, ABSTRACT_LIMIT = 4500, 200


def run(m, items):
    for kind, val in items:
        if kind == "h1":
            m.h(val, 1)
        elif kind in ("h2", "h3"):
            m.h(val, 2 if kind == "h2" else 3)
        elif kind == "p":
            m.para(val)
        elif kind == "eq":
            m.eq(val)
        elif kind == "bullets":
            m.bullets(val)
        elif kind == "fig":
            m.figure(FIG / val[0], val[1])
        elif kind == "table":
            val(m)


def compose(m, blind=False):
    TR.N = load()
    authors, affils = ([], {}) if blind else (TF.AUTHOR_LIST, TF.AFFILIATIONS)
    m.front_matter(SR.TITLE, authors, affils, SR.abstract(), None, affil_fields=TF.AFFIL_FIELDS)
    run(m, SR.full_main_items())
    run(m, SR.full_methods_items())
    for head, txt in SR.statements(blind):
        m.h(head, 2)
        m.para(txt, indent=False)
    R = {k: (t, d) for k, t, d in REFS}
    m.h("References", 1)
    m.references([format_reference_nature(*R[k]) for k in m.citer.order])
    for head, txt in SR.end_statements(blind):
        m.h(head, 2)
        m.para(txt, indent=False)
    return m


def _words(items):
    c = Citer()
    c.text_map = SR.SECTION_MAP
    n = 0
    for kind, val in items:
        texts = val if kind == "bullets" else ([val] if kind in ("h1", "h2", "h3", "p") else [])
        for v in texts:
            txt = re.sub(r"\*|⟨[^⟩]*⟩", lambda mm: "1" if mm.group(0).startswith("⟨") else "", c.convert(v))
            n += len(re.findall(r"\S+", txt))
    return n


def checks():
    TR.N = load()
    main = _words(SR.full_main_items())
    abst = len(re.findall(r"\S+", SR.abstract()))
    items = SR.full_main_items() + SR.full_methods_items()
    nt, nf = sum(k == "table" for k, _ in items), sum(k == "fig" for k, _ in items)
    print(f"title {SR.TITLE_WORDS} words (≤20) | abstract {abst} (≤{ABSTRACT_LIMIT}) | Introduction+Results+Discussion {main} "
          f"(≤{MAIN_LIMIT}) | Methods {_words(SR.full_methods_items())} (not counted) | {nt} tables, {nf} figures")
    assert abst <= ABSTRACT_LIMIT and main <= MAIN_LIMIT and SR.TITLE_WORDS <= 20
    return main


def word_to_pdf(docx: Path, pdf: Path):
    ps = (f"$w=New-Object -ComObject Word.Application; $w.Visible=$false; "
          f"$d=$w.Documents.Open('{docx}',$false,$true); $d.ExportAsFixedFormat('{pdf}',17); "
          f"$n=$d.ComputeStatistics(2); $d.Close(0); $w.Quit(); Write-Output $n")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    if r.returncode != 0 or not pdf.exists():
        raise RuntimeError("Word export failed: " + r.stderr[-800:])
    return r.stdout.strip()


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
        f"The article is self-contained: the Introduction, Results and Discussion have {main_words:,} words, and the Methods give "
        "the full data construction, methodology and diagnostics.",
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
            run_ = para.add_run(line)
            if k < len(lines) - 1:
                run_.add_break()
    d.save(OUTDIR / "SciRep_Cover_Letter.docx")


def build():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for old in OUTDIR.glob("SciRep_Supplementary_Information.*"):    # earlier two-file version
        old.unlink()
    main_words = checks()
    dry = Manuscript(citer=Citer(), retitle=SR.strip_number)
    dry.citer.text_map = SR.SECTION_MAP
    compose(dry)
    seed = dry.citer
    c = Citer()
    c.text_map = SR.SECTION_MAP
    c.order = list(seed.order)
    c.figs = {s: str(k + 1) for k, s in enumerate(seed.fig_seen)}
    c.tabs = {s: str(k + 1) for k, s in enumerate(seed.tab_seen)}
    m = Manuscript(citer=c, retitle=SR.strip_number)
    compose(m)
    docx = OUTDIR / "SciRep_Manuscript.docx"
    m.save(docx)
    pages = word_to_pdf(docx.resolve(), (OUTDIR / "SciRep_Manuscript.pdf").resolve())
    print(f"saved SciRep_Manuscript.docx and .pdf ({pages} pages); cited works {len(seed.order)}; "
          f"unresolved: {sorted(set(seed.unresolved)) or 'none'}")
    cover_letter(main_words)
    zpath = OUTDIR.parent / "SciRep_submission.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUTDIR, OUTDIR.name + "/")
        for f in sorted(OUTDIR.iterdir()):
            if f.suffix in (".docx", ".pdf"):
                z.write(f, f"{OUTDIR.name}/{f.name}")
    print("saved SciRep_Cover_Letter.docx and", zpath.name)


if __name__ == "__main__":
    build()
