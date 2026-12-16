"""LaTeX back end with the same interface as docx_builder.Manuscript.

Writes a .tex file in Elsevier's elsarticle template (elsarticle-template-num.tex: preprint, 12pt, frontmatter with
\\author[label], \\affiliation{organization=...}, abstract, highlights and keyword environments, numbered natbib
citations, thebibliography in elsarticle-num style) and compiles it with pdflatex (MiKTeX). Tables use booktabs rules.
Inline markup in body text: *italic*, **bold**, ^{sup}, _{sub}."""
from __future__ import annotations

import re
import sys
import shutil
import subprocess
from pathlib import Path

from citations import Citer, MARK, auto_widths, split_cell

TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|\^\{.+?\}|_\{.+?\})")
URL = re.compile(r"https?://[^\s)]+[^\s).,;]")
HEADNUM = re.compile(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?\.?\s+(.*)$")

# characters outside what inputenc/OT1 sets in text mode; mapped in the preamble
UNICODE_MATH = {
    "−": r"\ensuremath{-}", "×": r"\ensuremath{\times}", "≈": r"\ensuremath{\approx}", "≥": r"\ensuremath{\geq}",
    "≤": r"\ensuremath{\leq}", "≠": r"\ensuremath{\neq}", "±": r"\ensuremath{\pm}", "→": r"\ensuremath{\rightarrow}",
    "∈": r"\ensuremath{\in}", "√": r"\ensuremath{\surd}", "∞": r"\ensuremath{\infty}", "·": r"\ensuremath{\cdot}",
    "α": r"\ensuremath{\alpha}", "β": r"\ensuremath{\beta}", "γ": r"\ensuremath{\gamma}", "δ": r"\ensuremath{\delta}",
    "ε": r"\ensuremath{\varepsilon}", "μ": r"\ensuremath{\mu}", "ν": r"\ensuremath{\nu}", "ρ": r"\ensuremath{\rho}",
    "σ": r"\ensuremath{\sigma}", "τ": r"\ensuremath{\tau}", "χ": r"\ensuremath{\chi}", "ℓ": r"\ensuremath{\ell}",
    "Δ": r"\ensuremath{\Delta}", "Σ": r"\ensuremath{\Sigma}", "λ": r"\ensuremath{\lambda}", "θ": r"\ensuremath{\theta}",
    "π": r"\ensuremath{\pi}", "η": r"\ensuremath{\eta}", "κ": r"\ensuremath{\kappa}", "ψ": r"\ensuremath{\psi}",
    "²": r"\ensuremath{^{2}}", "³": r"\ensuremath{^{3}}", "¹": r"\ensuremath{^{1}}", "₀": r"\ensuremath{_{0}}",
    "₁": r"\ensuremath{_{1}}", "₂": r"\ensuremath{_{2}}", "₃": r"\ensuremath{_{3}}", "₄": r"\ensuremath{_{4}}",
    "₅": r"\ensuremath{_{5}}", "₆": r"\ensuremath{_{6}}", "′": r"\ensuremath{'}", "∑": r"\ensuremath{\sum}",
    "…": r"\ldots{}", "\u2009": r"\,", "\u202f": r"\,", "\u00a0": "~",
    "\ue000": r"\ensuremath{\hat{R}}", "\ue001": r"\ensuremath{\hat{\mathbf{w}}}",
}

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates" / "elsarticle"

PREAMBLE = r"""%% Elsevier elsarticle template (elsarticle-template-num.tex), numbered references
\PassOptionsToPackage{sort&compress}{natbib}
\documentclass[preprint,12pt]{elsarticle}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[english]{babel}
\usepackage{amssymb}
\usepackage{amsmath}
\usepackage{tabularx}
\usepackage{array}
\usepackage{booktabs}
\usepackage[hyphens]{url}
\usepackage[section]{placeins}
\usepackage[bookmarksnumbered,colorlinks,plainpages=false,allcolors=blue]{hyperref}
\graphicspath{{./}{./figures/}}

\makeatletter
\setlength{\@fptop}{0pt}\setlength{\@fpsep}{14pt plus 1fil}\setlength{\@fpbot}{0pt plus 1fil}
\makeatother

\hyphenation{results returns weights weighting weightings surrogate surrogates}
\emergencystretch=1.5em

\newcommand\norm[1]{\left\lVert#1\right\rVert}
\DeclareMathOperator*{\argmax}{arg\,max}
"""


def _esc_plain(s: str) -> str:
    out = []
    for ch in s:
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch in "&%$#_{}":
            out.append("\\" + ch)
        elif ch == "~":
            out.append(r"\ensuremath{\sim}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch == "<":
            out.append(r"\ensuremath{<}")
        elif ch == ">":
            out.append(r"\ensuremath{>}")
        elif ch == "|":
            out.append(r"\ensuremath{|}")
        else:
            out.append(ch)
    return "".join(out)


def _esc(s: str) -> str:
    """Escape plain text, keeping URLs (\\url) and citation markers (\\cite)."""
    parts, pos = [], 0
    pat = re.compile(URL.pattern + "|" + MARK.pattern + "|(.)\u0302")
    for m in pat.finditer(s):
        parts.append(_esc_plain(s[pos:m.start()]))
        tok = m.group(0)
        if tok.endswith("\u0302"):
            base = tok[0]
            parts.append("\\ensuremath{\\hat{" + UNICODE_MATH.get(base, base) + "}}")
        elif tok.startswith("⟦"):
            keys = m.group(1)
            prev = parts[-1] if parts else ""
            if prev.endswith(" "):
                parts[-1] = prev[:-1] + "~"
                parts.append(r"\cite{" + keys + "}")
            elif prev.endswith("(") or prev.endswith("; ") or prev == "":
                parts.append(r"[\citealp{" + keys + "}]")
            else:
                parts.append(r"\cite{" + keys + "}")
        else:
            parts.append(r"\url{" + tok + "}")
        pos = m.end()
    parts.append(_esc_plain(s[pos:]))
    return "".join(parts)


class LatexManuscript:
    def __init__(self, citer: Citer | None = None, authoryear=False, float_prefix="", retitle=None):
        self.citer = citer or Citer()
        self.authoryear = authoryear          # elsarticle 'authoryear' option, Harvard reference list
        self.citer.authoryear = authoryear
        self.float_prefix = float_prefix      # e.g. "IA." for an Internet Appendix
        self.retitle = retitle                # optional function applied to heading text
        self.body: list[str] = []
        self.fig_n = self.tab_n = self.eq_n = 0
        self.figs: list[Path] = []
        self.front = ""

    # ------------------------------------------------------------ text
    def tex(self, text: str) -> str:
        text = self.citer.convert(text)
        out = []
        for part in TOKEN.split(text):
            if not part:
                continue
            if part.startswith("**") and part.endswith("**"):
                out.append(r"\textbf{" + self.tex_inner(part[2:-2]) + "}")
            elif part.startswith("*") and part.endswith("*") and len(part) > 2:
                out.append(r"\emph{" + self.tex_inner(part[1:-1]) + "}")
            elif part.startswith("^{"):
                out.append(r"\textsuperscript{" + _esc(part[2:-1]) + "}")
            elif part.startswith("_{"):
                out.append(r"\textsubscript{" + _esc(part[2:-1]) + "}")
            else:
                out.append(_esc(part))
        return "".join(out)

    def tex_inner(self, text):
        return "".join(_esc(p) if not TOKEN.fullmatch(p or "x") else self.tex(p) for p in TOKEN.split(text) if p)

    # ------------------------------------------------------------ front matter
    def front_matter(self, title, authors, affils, abstract, keywords, highlights=(), journal="", affil_fields=None, jel=None,
                     **_):
        """authors: list of (name, affil_label, email, corresponding); affils: {label: text};
        affil_fields: {label: {organization, city, postcode, state, country}} (elsarticle \\affiliation keys)."""
        self.journal = journal
        out = ["\\begin{frontmatter}", "", f"\\title{{{self.tex(title)}}}", ""]
        for name, lab, email, corr in authors:
            out.append(f"\\author[{lab}]{{{_esc(name)}" + ("\\corref{cor1}" if corr else "") + "}")
            out.append(f"\\ead{{{email}}}")
        if any(a[3] for a in authors):
            out.append("\\cortext[cor1]{Corresponding author.}")
        for lab in affils:
            f = (affil_fields or {}).get(lab)
            if f:
                keys = ",\n            ".join(f"{k}={{{_esc(v)}}}" for k, v in f.items())
                out.append(f"\\affiliation[{lab}]{{{keys}}}")
            else:
                out.append(f"\\affiliation[{lab}]{{organization={{{_esc(affils[lab])}}}}}")
        if abstract:
            out += ["", "\\begin{abstract}", self.tex(abstract), "\\end{abstract}", ""]
        if highlights:
            out += ["\\begin{highlights}"] + [r"\item " + self.tex(h) for h in highlights] + ["\\end{highlights}", ""]
        kw = " \\sep ".join(self.tex(k.strip()) for k in (keywords or "").split(";") if k.strip())
        if jel:
            kw += "\n\\JEL " + " \\sep ".join(jel)
        if kw:
            out += ["\\begin{keyword}", kw, "\\end{keyword}", ""]
        out += ["\\end{frontmatter}", ""]
        self.front = "\n".join(out)

    # ------------------------------------------------------------ structure
    def h(self, text, level=1):
        if self.retitle:
            text = self.retitle(text)
        m = HEADNUM.match(text)
        cmd = {1: "section", 2: "subsection", 3: "subsubsection"}[level]
        ap = re.match(r"^Appendix ([A-Z])\.\s+(.*)$", text)
        if ap:
            self.body.append(f"\n\\section{{{self.tex(ap.group(2))}}}\\label{{app:{ap.group(1)}}}")
        elif m and level == 1 and m.group(2) is None:
            self.body.append(f"\n%{'=' * 69}\n\\setcounter{{section}}{{{int(m.group(1)) - 1}}}"
                             f"\\section{{{self.tex(m.group(4))}}}\\label{{sec:{m.group(1)}}}\n%{'=' * 69}")
        elif m and level == 2:
            self.body.append(f"\n\\setcounter{{subsection}}{{{int(m.group(2)) - 1}}}\\subsection{{{self.tex(m.group(4))}}}")
        elif m and level == 3:
            self.body.append(f"\n\\setcounter{{subsubsection}}{{{int(m.group(3) or 1) - 1}}}"
                             f"\\subsubsection{{{self.tex(m.group(4))}}}")
        else:
            self.body.append(f"\n\\{cmd}*{{{self.tex(text)}}}\n\\addcontentsline{{toc}}{{{cmd}}}{{{self.tex(text)}}}")

    def para(self, text, indent=True, **_):
        self.body.append(("" if indent else "\\noindent ") + self.tex(text) + "\n")

    def runin(self, head, text):
        self.body.append(r"\noindent\textbf{" + self.tex(head) + ".} " + self.tex(text) + "\n")

    def bullets(self, items, numbered=False):
        env = "enumerate" if numbered else "itemize"
        self.body.append(f"\\begin{{{env}}}\n" + "\n".join(r"\item " + self.tex(i) for i in items) + f"\n\\end{{{env}}}")

    def page_break(self):
        self.body.append(r"\clearpage")

    def eq(self, latex, number=True):
        latex = re.sub(r"\\mathrm\{arg\\,max\}_", r"\\argmax_", latex)
        self.eq_n += 1
        env = "equation" if number else "equation*"
        self.body.append(f"\\begin{{{env}}}\n\t{latex}\n\\end{{{env}}}")
        return self.eq_n

    # ------------------------------------------------------------ floats
    def figure(self, path, caption, width_in=6.3):
        self.fig_n += 1
        self.citer.fig_seen.append(Path(path).stem)
        path = Path(path)
        pdf = path.with_suffix(".pdf")
        src = pdf if pdf.exists() else path
        self.figs.append(src)
        frac = min(1.0, width_in / 6.27)
        self.body.append("\\begin{figure}[!htbp]\n\t\\centering\n"
                         f"\t\\includegraphics[width={frac:.2f}\\linewidth]{{{src.stem}}}\n"
                         f"\t\\caption{{{self.tex(caption)}}}\n\t\\label{{fig:{self.fig_n}}}\n\\end{{figure}}")
        return self.fig_n

    def _stack(self, lines, bold=False):
        cells = [self.tex(x) for x in lines]
        if bold:
            cells = [r"\textbf{" + c + "}" for c in cells]
        if len(cells) == 1:
            return cells[0]
        # "{}" stops a line that starts with "[" being read as the optional argument of \\
        return r"\begin{tabular}[t]{@{}c@{}}" + r"\\".join("{}" + c for c in cells) + r"\end{tabular}"

    @staticmethod
    def _wrap(text, width):
        words, lines, cur = str(text).split(), [], ""
        for w in words:
            if cur and len(cur) + 1 + len(w) > width:
                lines.append(cur); cur = w
            else:
                cur = (cur + " " + w).strip()
        return lines + ([cur] if cur else [])

    def table(self, header, rows, caption, notes=None, col_widths=None, font_size=9, bold_first_col=False):
        self.tab_n += 1
        self.citer.tab_seen.append(sys._getframe(1).f_code.co_name)   # key = name of the building function
        n = len(header)
        size = r"\footnotesize" if (font_size >= 8 and n <= 6) else (r"\scriptsize" if font_size >= 7.5 else r"\tiny")
        lines = ["\\begin{table}[!htbp]", "\t\\centering", f"\t\\caption{{{self.tex(caption)}}}",
                 f"\t\\label{{tab:{self.tab_n}}}", f"\t{size}", "\t\\renewcommand{\\arraystretch}{1.25}"]
        if col_widths:
            # text tables: proportional wrapping columns, as in the template
            f = [w * n / sum(col_widths) for w in col_widths]
            spec = "".join(f">{{\\hsize={fj:.3f}\\hsize\\raggedright\\arraybackslash}}X" for fj in f)
            head = [r"\textbf{" + self.tex(str(h)) + "}" for h in header]
            body = [[self.tex(str(v)) for v in r] for r in rows]
            sep = "6pt" if n <= 5 else "4pt"
        else:
            # numeric tables: wrapping first column, natural-width centred columns with stacked headers
            spec = ">{\\raggedright\\arraybackslash}X" + "".join("c" for _ in range(n - 1))
            head = [r"\textbf{" + self.tex(str(header[0])) + "}"]
            body = [[self.tex(str(r[0]))] for r in rows]
            for jj in range(1, n):
                cells = [split_cell(r[jj]).split("\n") for r in rows]
                width = max([len(x) for c in cells for x in c] + [len(w) for w in str(header[jj]).split()] + [4])
                head.append(self._stack(self._wrap(header[jj], width), bold=True))
                for k, c in enumerate(cells):
                    body[k].append(self._stack(c))
            sep = "4pt" if n <= 7 else "2pt"
        if bold_first_col:
            for b in body:
                b[0] = r"\textbf{" + b[0] + "}"
        lines += [f"\t\\setlength{{\\tabcolsep}}{{{sep}}}", f"\t\\begin{{tabularx}}{{\\textwidth}}{{{spec}}}", "\t\t\\toprule",
                  "\t\t" + " & ".join(head) + r" \\", "\t\t\\midrule"]
        for k, b in enumerate(body):
            gap = r"[3pt]" if (col_widths and k < len(body) - 1) else ""
            lines += ["\t\t" + " & ".join(b) + r" \\" + gap]
        lines += ["\t\t\\bottomrule", "\t\\end{tabularx}"]
        if notes:
            lines.append("\t\\par\\smallskip\\parbox{\\textwidth}{\\scriptsize\\raggedright " + self.tex(notes) + "}")
        lines.append("\\end{table}")
        self.body.append("\n".join(lines))
        return self.tab_n

    # ------------------------------------------------------------ back matter
    def references(self, entries):
        """entries: list of (key, latex_formatted_reference) in citation order."""
        out = ["\n%" + "=" * 69, "\\begin{thebibliography}{00}", "%" + "=" * 69]
        for e in entries:
            key, txt, label = (e + (None,))[:3]
            out.append(f"\n\\bibitem[{{{label}}}]{{{key}}}\n{txt}" if label else f"\n\\bibitem{{{key}}}\n{txt}")
        out.append("\n\\end{thebibliography}")
        self.body.append("\n".join(out))

    def appendix(self):
        # elsarticle's \\appendix labels sections "Appendix A"; keep figure and table numbers continuous with the text
        self.body.append("\n\\appendix\n\\makeatletter\\gdef\\thefigure{\\arabic{figure}}\\gdef\\thetable{\\arabic{table}}\\makeatother")

    # ------------------------------------------------------------ output
    def source(self):
        used = set("".join(self.body) + self.front)
        decl = "\n".join(f"\\DeclareUnicodeCharacter{{{ord(ch):04X}}}{{{rep}}}" for ch, rep in UNICODE_MATH.items()
                         if ch in used)
        journal = f"\\journal{{{_esc(getattr(self, 'journal', '') or '')}}}\n" if getattr(self, "journal", "") else ""
        pre = PREAMBLE
        if self.authoryear:
            pre = pre.replace("\\PassOptionsToPackage{sort&compress}{natbib}\n", "").replace(
                "\\documentclass[preprint,12pt]{elsarticle}", "\\documentclass[preprint,12pt,authoryear]{elsarticle}")
        floats = ""
        if self.float_prefix:
            fp = self.float_prefix
            floats = (f"\\renewcommand{{\\thetable}}{{{fp}\\arabic{{table}}}}\\renewcommand{{\\thefigure}}{{{fp}\\arabic{{figure}}}}"
                      f"\\renewcommand{{\\theequation}}{{{fp}\\arabic{{equation}}}}\n")
        return (pre + decl + "\n" + journal + "\n\\begin{document}\n" + floats + "\n" + self.front + "\n" + "\n\n".join(self.body)
                + "\n\n\\end{document}\n")

    def save(self, tex_path: Path, compile_pdf=True):
        tex_path = Path(tex_path)
        out = tex_path.parent
        (out / "figures").mkdir(parents=True, exist_ok=True)
        for f in self.figs:
            shutil.copy2(f, out / "figures" / f.name)
        for f in ("elsarticle.cls", "elsarticle-num.bst"):
            shutil.copy2(TEMPLATE_DIR / f, out / f)
        tex_path.write_text(self.source(), encoding="utf-8")
        if compile_pdf:
            return compile_tex(tex_path)
        return None


def find_pdflatex():
    exe = shutil.which("pdflatex")
    if exe:
        return exe
    for base in (Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64", Path("C:/Program Files/MiKTeX/miktex/bin/x64")):
        if (base / "pdflatex.exe").exists():
            return str(base / "pdflatex.exe")
    raise FileNotFoundError("pdflatex not found (install MiKTeX or TeX Live)")


def compile_tex(tex_path: Path):
    exe = find_pdflatex()
    log = ""
    for _ in range(3):   # citations, cross-references, hyperref bookmarks
        r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", tex_path.name], cwd=tex_path.parent,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        log = r.stdout
        if r.returncode != 0:
            raise RuntimeError("pdflatex failed:\n" + log[-4000:])
    warn = [l for l in log.splitlines() if re.search(r"Warning|Overfull|undefined", l)]
    return tex_path.with_suffix(".pdf"), warn
