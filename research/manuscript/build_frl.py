"""Build the Finance Research Letters submission in Elsevier's elsarticle template (author-year option):

  deliverables/FRL_submission/
    FRL_Manuscript.{docx,pdf}            letter, at most 2,500 words of main text (checked here)
    FRL_Manuscript_blinded.{docx,pdf}    the same without authors, CRediT statement or repository link
    FRL_Internet_Appendix.{docx,pdf}     data, methodology, detailed results, robustness and BART diagnostics
    FRL_Highlights.docx                  highlights as a separate file
    FRL_Cover_Letter.docx                cover letter to the editors
    *_LaTeX/main.tex                     LaTeX sources (elsarticle.cls included)

Usage: python build_frl.py
"""
from __future__ import annotations

import datetime as dt
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_manuscript import FIG, REFS, ROOT, TB, TF, TM, TR, Citer, LatexManuscript, Manuscript, latex_escape, load, run_items
from citations import format_reference_harv
import text_letter as TL

OUTDIR = ROOT.parent / "deliverables" / "FRL_submission"
JOURNAL = "Finance Research Letters"
WORD_LIMIT = 2500

# Elsevier's wording for the declaration of generative AI use in the writing process. Set to True if AI tools were used to
# prepare the manuscript: Elsevier's policy requires the statement in that case.
INCLUDE_AI_DECLARATION = True
AI_DECLARATION = ("During the preparation of this work the authors used Claude (Anthropic) in order to draft and edit the text, "
                  "write and check the analysis code, and typeset the manuscript. After using this "
                  "tool/service, the authors reviewed and edited the content as needed and take full responsibility for the content "
                  "of the published article.")

# ------------------------------------------------------------------ Internet Appendix: sections of the long paper, relabelled
IA_SECTIONS = {"4": "B", "5": "C", "6": "D", "7": "E", "8": "F"}


def ia_retitle(text):
    m = re.match(r"^(\d+)((?:\.\d+)*)\.?\s+(.*)$", text)
    if m and m.group(1) in IA_SECTIONS:
        return f"{IA_SECTIONS[m.group(1)]}{m.group(2)} {m.group(3)}"
    return text


def _ia_section_ref(m):
    top, sub = m.group(1), m.group(2)
    if top == "9":
        return "Section 4 of the letter"
    lab = IA_SECTIONS.get(top, top)
    return f"Section {lab}" + (f".{sub}" if sub else "")


IA_TEXT_MAP = [(r"Section (\d)(?:\.(\d+))?\b", _ia_section_ref), (r"\bAppendix A\b", "Section G")]


def ia_citer():
    c = Citer()
    c.text_map = IA_TEXT_MAP
    return c


def compose_ia(m):
    TR.N = load()
    m.front_matter(f"Internet Appendix for “{TL.TITLE}”", [], {}, None, None, journal=JOURNAL)
    m.para("This Internet Appendix supports the letter. Section A positions the study against its closest predecessors, Sections B "
           "and C describe the data and the methodology in full, Section D reports the detailed results and robustness checks, "
           "Section E discusses them, Section F lists the limitations and Section G documents the BART sampler. Tables and figures "
           "are numbered IA.1, IA.2, …; section numbers refer to this appendix.", indent=False)
    m.h("A. Closest studies", 1)
    m.para("Table ⟨table_lit⟩ summarises the studies closest to the letter and how it differs from them.", indent=False)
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
    harvard_references(m)
    return m


# ------------------------------------------------------------------ letter
def run_letter_items(m, items):
    for kind, val in items:
        if kind == "h1":
            m.h(val, 1)
        elif kind == "h2":
            m.h(val, 2)
        elif kind == "p":
            m.para(val)
        elif kind == "fig":
            m.figure(FIG / val[0], val[1])
        elif kind == "table":
            val(m)


def compose_letter(m, blind=False):
    TR.N = load()
    authors, affils = ([], {}) if blind else (TF.AUTHOR_LIST, TF.AFFILIATIONS)
    m.front_matter(TL.TITLE, authors, affils, TL.abstract(), TL.KEYWORDS, highlights=TL.HIGHLIGHTS, journal=JOURNAL,
                   affil_fields=TF.AFFIL_FIELDS, jel=TL.JEL)
    run_letter_items(m, TL.body_items())
    decl = [] if blind else [("CRediT authorship contribution statement", TB.CREDIT)]
    decl += [("Declaration of competing interest", TB.COMPETING), ("Funding", TB.FUNDING),
             ("Data availability", TB.DATA_AVAIL), ("Code availability", TB.CODE_AVAIL_BLIND if blind else TB.CODE_AVAIL)]
    if INCLUDE_AI_DECLARATION:
        decl.append(("Declaration of generative AI and AI-assisted technologies in the writing process", AI_DECLARATION))
    decl.append(("Supplementary material", "An Internet Appendix with the data construction, the full methodology, detailed "
                                           "results, robustness checks and BART diagnostics accompanies this letter."))
    for head, txt in decl:
        m.h(head, 1)
        m.para(txt, indent=False)
    harvard_references(m)
    return m


def harvard_references(m):
    R = {k: (t, d) for k, t, d in REFS}
    latex = isinstance(m, LatexManuscript)
    ents = []
    for k in m.citer.order:
        label, sort, body = format_reference_harv(*R[k], latex=latex, esc=latex_escape if latex else (lambda s: s))
        ents.append((sort, k, label, body))
    ents.sort()
    labels = [e[2] for e in ents]
    dup = {l for l in labels if labels.count(l) > 1}
    assert not dup, f"identical author-year labels need a/b suffixes: {dup}"
    if latex:
        m.references([(k, body, label) for _, k, label, body in ents])
    else:
        m.h("References", 1)
        m.references([body for *_, body in ents])


def letter_word_count():
    """Main-text words (headings and paragraphs), as counted by Elsevier: abstract, tables, figures, captions, notes,
    declarations, references and the Internet Appendix excluded; in-text citations included."""
    TR.N = load()
    c = Citer(); c.authoryear = True
    words = 0
    for kind, val in TL.body_items():
        if kind in ("h1", "h2", "p"):
            txt = re.sub(r"\*|⟨[^⟩]*⟩", lambda m: "1" if m.group(0).startswith("⟨") else "", c.convert(val))
            words += len(re.findall(r"\S+", txt))
    return words


# ------------------------------------------------------------------ build
def _dry(compose, citer, **kw):
    lm = LatexManuscript(citer=citer, authoryear=True, **kw)
    compose(lm)
    return lm.citer


def _final(citer, seen_figs, seen_tabs, prefix="", fixed=None):
    c = Citer()
    c.text_map = citer.text_map
    c.ia = citer.ia
    c.order = list(citer.order)
    c.figs = {s: f"{prefix}{k + 1}" for k, s in enumerate(seen_figs)}
    c.tabs = {s: f"{prefix}{k + 1}" for k, s in enumerate(seen_tabs)}
    c.figs.update(fixed or {})
    return c


def _save(compose, citer_seed, stem, prefix="", retitle=None, fixed=None, **ckw):
    OUTDIR.mkdir(parents=True, exist_ok=True)
    cw = _final(citer_seed, citer_seed.fig_seen, citer_seed.tab_seen, prefix, fixed)
    m = Manuscript(citer=cw, authoryear=True, float_prefix=prefix, retitle=retitle)
    compose(m, **ckw)
    m.save(OUTDIR / f"{stem}.docx")
    cl = _final(citer_seed, citer_seed.fig_seen, citer_seed.tab_seen, prefix, fixed)
    lm = LatexManuscript(citer=cl, authoryear=True, float_prefix=prefix, retitle=retitle)
    compose(lm, **ckw)
    tex = OUTDIR / f"{stem}_LaTeX" / "main.tex"
    pdf, warn = lm.save(tex)
    shutil.copy2(pdf, OUTDIR / f"{stem}.pdf")
    for ext in (".aux", ".log", ".out", ".spl", ".pdf"):
        tex.with_suffix(ext).unlink(missing_ok=True)
    print("saved", stem, "(docx, pdf, LaTeX)")
    for w in warn:
        if "Overfull" in w or "undefined" in w:
            print("  latex:", w)
    return lm.citer


def highlights_docx():
    from docx import Document
    from docx.shared import Pt
    d = Document()
    st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
    d.add_heading("Highlights", level=1)
    for h in TL.HIGHLIGHTS:
        d.add_paragraph(h, style="List Bullet")
    d.save(OUTDIR / "FRL_Highlights.docx")


def cover_letter_docx(n_words):
    from docx import Document
    from docx.shared import Pt
    d = Document()
    st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
    corr = [a for a in TF.AUTHOR_LIST if a[3]][0]
    paras = [
        dt.date.today().strftime("%d %B %Y").lstrip("0"),
        "The Editors\nFinance Research Letters",
        "Dear Editors,",
        f"We submit the manuscript “{TL.TITLE}” for consideration as a research letter in Finance Research Letters.",
        "Mixture-design decision support systems learn a surface that maps the weights of stock-picking concepts to portfolio "
        "performance and then optimise it. The letter asks whether such learned factor-weight surfaces remain valid in the next "
        "market regime, which is how they are used. Using the public UCI mixture-design data and a reproducible laboratory of "
        "63 weightings over twelve five-year US regimes built from the Kenneth R. French Data Library, we show that the surfaces "
        "are risk models, not return models. Rankings by total and systematic risk persist across regimes, whereas rankings by "
        "return, alpha and Sharpe ratio do not. No surrogate, including Bayesian additive regression trees, transfers better "
        "than the raw back-test, and surrogate-chosen weights reduce volatility but do not beat equal weights in a 58-year "
        "walk-forward test, before or after trading costs.",
        "We believe the letter suits the journal's readership: it speaks to factor investing, portfolio choice and the "
        "out-of-sample evaluation of machine-learning methods in finance, and it delivers a clear, practically relevant result "
        "with dependence-aware inference. The main text has "
        f"{n_words:,} words, and the full evidence is in an Internet Appendix.",
        "All data, code, raw predictions and the scripts that rebuild every table and figure are publicly available at "
        f"{TB.REPO_URL} and are archived at Zenodo under the DOI {TB.ZENODO_DOI} (https://doi.org/{TB.ZENODO_DOI}).",
        "The manuscript is original, has not been published, and is not under consideration elsewhere. All authors approved the "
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
    d.save(OUTDIR / "FRL_Cover_Letter.docx")


def build():
    # 1. Internet Appendix (its numbering is needed by the letter)
    ia_seed = _dry(compose_ia, ia_citer(), float_prefix="IA.", retitle=ia_retitle)
    fixed = {"fig1_study_design": "1 of the letter"}
    ia_seed.figs = fixed
    ia_seed_final = _dry(compose_ia, _final(ia_seed, ia_seed.fig_seen, ia_seed.tab_seen, "IA.", fixed),
                         float_prefix="IA.", retitle=ia_retitle)
    ia_seed_final.text_map = IA_TEXT_MAP
    _save(lambda m: compose_ia(m), ia_seed_final, "FRL_Internet_Appendix", prefix="IA.", retitle=ia_retitle, fixed=fixed)
    ia_map = {s: f"IA.{k + 1}" for k, s in enumerate(ia_seed_final.tab_seen)}
    ia_map.update({s: f"IA.{k + 1}" for k, s in enumerate(ia_seed_final.fig_seen)})
    # 2. letter, standard and blinded
    n_words = letter_word_count()
    print(f"letter main text: {n_words} words (limit {WORD_LIMIT})")
    assert n_words <= WORD_LIMIT, f"main text has {n_words} words, above the {WORD_LIMIT}-word limit"
    for blind, stem in ((False, "FRL_Manuscript"), (True, "FRL_Manuscript_blinded")):
        c = Citer(); c.ia = ia_map
        seed = _dry(lambda m: compose_letter(m, blind), c)
        seed.ia = ia_map
        _save(lambda m: compose_letter(m, blind), seed, stem)
        print("  cited works:", len(seed.order), "| unresolved:", sorted(set(seed.unresolved)) or "none")
    highlights_docx()
    cover_letter_docx(n_words)
    print("saved FRL_Highlights.docx and FRL_Cover_Letter.docx in", OUTDIR)


if __name__ == "__main__":
    build()
