"""Small helper layer over python-docx that reproduces the layout of Elsevier's elsarticle preprint (the LaTeX
template used for the PDF): US Letter, 5.4-inch text block, 12 pt serif on a 14.4 pt line pitch with indented
paragraphs, a Highlights page, centred title/authors/affiliations with a starred corresponding-author footnote,
abstract and keywords between rules, "1. Section" bold and "1.1. Subsection" italic headings, booktabs-style tables
(top, header and bottom rules only) with the caption above, "Figure n:" captions below figures, numbered
references in elsarticle-num style and native Word equations (LaTeX -> MathML -> OMML through Office's
MML2OMML.XSL). Inline markup in body text: *italic*, **bold**, ^{sup}, _{sub}."""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.opc.constants import CONTENT_TYPE as CT, RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import XmlPart
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor
from latex2mathml.converter import convert as latex_to_mathml
from lxml import etree

from citations import Citer, MARK, auto_widths, split_cell

XSL_PATH = Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL")
_XSLT = etree.XSLT(etree.parse(str(XSL_PATH))) if XSL_PATH.exists() else None
FONT = "Times New Roman"
TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|\^\{.+?\}|_\{.+?\})")
HEADNUM = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(.*)$")
TEXT_W = 13.70   # cm, elsarticle preprint text width (388 pt)
PITCH = Pt(14.4)  # elsarticle 12pt baseline skip
INDENT = Pt(17)   # paragraph indent


class Manuscript:
    def __init__(self, citer: Citer | None = None, line_numbers=False, authoryear=False, float_prefix="", retitle=None):
        self.citer = citer or Citer()
        self.authoryear = authoryear
        self.citer.authoryear = authoryear
        self.float_prefix = float_prefix
        self.retitle = retitle
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name = FONT
        st.font.size = Pt(12)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        pf = st.paragraph_format
        pf.line_spacing = PITCH
        pf.space_after = Pt(0)
        for lvl, size in ((1, 12), (2, 12), (3, 12)):
            h = self.doc.styles[f"Heading {lvl}"]
            h.font.name = FONT
            h.font.size = Pt(size)
            h.font.bold = lvl == 1
            h.font.italic = lvl > 1
            h.font.color.rgb = RGBColor(0, 0, 0)
            h.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
            rf = h.element.rPr.rFonts
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                if rf.get(qn(a)) is not None:
                    del rf.attrib[qn(a)]
            for a in ("w:ascii", "w:hAnsi", "w:cs"):
                rf.set(qn(a), FONT)
            h.paragraph_format.space_before = Pt(18 if lvl == 1 else 12)
            h.paragraph_format.space_after = Pt(8 if lvl == 1 else 6)
            h.paragraph_format.keep_with_next = True
            h.paragraph_format.line_spacing = 1.0
        for name in ("List Bullet", "List Number"):
            self.doc.styles[name].paragraph_format.space_after = Pt(3)
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Inches(8.5), Inches(11)
        sec.left_margin = sec.right_margin = Pt(111)
        sec.top_margin, sec.bottom_margin = Pt(108), Pt(90)
        if line_numbers:
            ln = OxmlElement("w:lnNumType")
            ln.set(qn("w:countBy"), "1")
            ln.set(qn("w:restart"), "continuous")
            sec._sectPr.append(ln)
        self._footnotes = None
        self.fig_n = self.tab_n = self.eq_n = 0
        self._no_indent = True     # first paragraph after a heading is not indented (LaTeX convention)

    # ------------------------------------------------------------- basics
    def _page_numbers(self, sec, footer=None):
        p = (footer or sec.footer).paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run()
        r.font.size = Pt(10)
        for t, txt in (("begin", None), (None, "PAGE"), ("end", None)):
            if t:
                f = OxmlElement("w:fldChar")
                f.set(qn("w:fldCharType"), t)
                r._r.append(f)
            else:
                it = OxmlElement("w:instrText")
                it.set(qn("xml:space"), "preserve")
                it.text = txt
                r._r.append(it)

    def _cite(self, text):
        text = self.citer.convert(text)
        return MARK.sub(lambda m: self.citer.numbers_text(m.group(1).split(",")), text)

    def _runs(self, p, text, size=None, italic_all=False, bold_all=False, cite=True):
        if cite:
            text = self._cite(text)
        for part in TOKEN.split(text):
            if not part:
                continue
            if part.startswith("**") and part.endswith("**"):
                r = p.add_run(part[2:-2]); r.bold = True
            elif part.startswith("*") and part.endswith("*") and len(part) > 2:
                r = p.add_run(part[1:-1]); r.italic = True
            elif part.startswith("^{"):
                r = p.add_run(part[2:-1]); r.font.superscript = True
            elif part.startswith("_{"):
                r = p.add_run(part[2:-1]); r.font.subscript = True
            else:
                r = p.add_run(part)
            if italic_all:
                r.italic = True
            if bold_all:
                r.bold = True
            if size:
                r.font.size = Pt(size)
        return p

    def _p(self, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=0, line=PITCH, before=None):
        p = self.doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.line_spacing = line
        if before is not None:
            p.paragraph_format.space_before = Pt(before)
        return p

    # ------------------------------------------------------------- footnotes
    def _footnotes_part(self):
        if self._footnotes is None:
            xml = (f'<w:footnotes {nsdecls("w")}>'
                   '<w:footnote w:type="separator" w:id="-1"><w:p><w:pPr><w:spacing w:after="0" w:line="240" '
                   'w:lineRule="auto"/></w:pPr><w:r><w:separator/></w:r></w:p></w:footnote>'
                   '<w:footnote w:type="continuationSeparator" w:id="0"><w:p><w:pPr><w:spacing w:after="0" w:line="240" '
                   'w:lineRule="auto"/></w:pPr><w:r><w:continuationSeparator/></w:r></w:p></w:footnote></w:footnotes>')
            part = XmlPart(PackURI("/word/footnotes.xml"), CT.WML_FOOTNOTES, parse_xml(xml), self.doc.part.package)
            self.doc.part.relate_to(part, RT.FOOTNOTES)
            self._footnotes = part
        return self._footnotes

    def footnote(self, p, lines, mark=None):
        """Footnote with one paragraph per entry of `lines`; `mark` (e.g. '∗') replaces the automatic number.
        Each line may be a string or a list of (text, italic) pieces."""
        part = self._footnotes_part()
        fid = len(part.element.findall(qn("w:footnote"))) - 1
        sup = '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:vertAlign w:val="superscript"/></w:rPr>'
        esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        def run(txt, italic=False):
            return (f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>{"<w:i/>" if italic else ""}'
                    f'<w:sz w:val="20"/></w:rPr><w:t xml:space="preserve">{esc(txt)}</w:t></w:r>')
        paras = []
        for k, line in enumerate([lines] if isinstance(lines, str) else lines):
            pieces = [(line, False)] if isinstance(line, str) else line
            ref = (f'<w:r>{sup}<w:t>{mark}</w:t></w:r>' if mark else f'<w:r>{sup}<w:footnoteRef/></w:r>') if k == 0 else ""
            paras.append(f'<w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:ind w:firstLine="340"/></w:pPr>'
                         f'{ref}{"".join(run(a, b) for a, b in pieces)}</w:p>')
        part.element.append(parse_xml(f'<w:footnote {nsdecls("w")} w:id="{fid}">{"".join(paras)}</w:footnote>'))
        if mark:
            p._p.append(parse_xml(f'<w:r {nsdecls("w")}>{sup}<w:footnoteReference w:customMarkFollows="1" w:id="{fid}"/></w:r>'))
            p._p.append(parse_xml(f'<w:r {nsdecls("w")}>{sup}<w:t>{mark}</w:t></w:r>'))
        else:
            p._p.append(parse_xml(f'<w:r {nsdecls("w")}>{sup}<w:footnoteReference w:id="{fid}"/></w:r>'))

    def _rule(self, p, side="top", sz=4):
        pPr = p._p.get_or_add_pPr()
        pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:{side} w:val="single" w:sz="{sz}" w:space="6" w:color="000000"/></w:pBdr>'))

    # ------------------------------------------------------------- front matter
    def front_matter(self, title, authors, affils, abstract, keywords, highlights=(), journal="", affil_fields=None, date=None,
                     jel=None, **_):
        """elsarticle preprint: Highlights page, then the title page (empty footer); page numbers from the next page."""
        import datetime as _dt
        date = date or _dt.date.today().strftime("%B %d, %Y").replace(" 0", " ")
        if highlights:
            h = self._p(WD_ALIGN_PARAGRAPH.LEFT, after=10, line=1.0, before=60)
            h.add_run("Highlights").font.size = Pt(17)
            t = self._p(WD_ALIGN_PARAGRAPH.LEFT, after=8, line=PITCH)
            r = t.add_run(title); r.bold = True
            if authors:
                self._p(WD_ALIGN_PARAGRAPH.LEFT, after=12).add_run(", ".join(a[0] for a in authors))
            for item in highlights:
                b = self.doc.add_paragraph(style="List Bullet")
                b.paragraph_format.line_spacing = PITCH
                b.paragraph_format.space_after = Pt(6)
                b.paragraph_format.left_indent = Cm(1.6)
                self._runs(b, item)
            # the title page starts a new section: its first-page footer carries the preprint line, numbering restarts at 1
            sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
            first = self.doc.sections[0]
            first.footer.is_linked_to_previous = False
            sec.footer.is_linked_to_previous = False
            sec.different_first_page_header_footer = True
            pg = sec._sectPr.find(qn("w:pgNumType"))
            if pg is None:
                pg = OxmlElement("w:pgNumType"); sec._sectPr.append(pg)
            pg.set(qn("w:start"), "1")
        else:
            sec = self.doc.sections[0]
            sec.different_first_page_header_footer = True
        self._page_numbers(sec)
        # current elsarticle leaves the title-page footer empty (Elsevier dropped the "Preprint submitted to" line in 2024)
        sec.first_page_footer.is_linked_to_previous = False

        p = self._p(WD_ALIGN_PARAGRAPH.CENTER, after=16, line=Pt(21), before=40)
        p.add_run(title).font.size = Pt(17)
        if authors:
            a = self._p(WD_ALIGN_PARAGRAPH.CENTER, after=6)
            corr = [x for x in authors if x[3]]
            for k, (name, lab, email, is_corr) in enumerate(authors):
                if k:
                    a.add_run(", ")
                a.add_run(name)
                s = a.add_run(lab + ("," if is_corr else "")); s.font.superscript = True
                if is_corr:
                    mails = []
                    for j, (nm, _, em, _) in enumerate(authors):
                        mails += [(em, False), (f" ({nm})" + (", " if j < len(authors) - 1 else ""), False)]
                    self.footnote(a, ["Corresponding author.", [("Email addresses: ", True)] + mails], mark="∗")
            for lab, txt in affils.items():
                f = (affil_fields or {}).get(lab)
                line = ", ".join([f["organization"], f["city"], f["postcode"], f["state"], f["country"]]) if f else txt
                q = self._p(WD_ALIGN_PARAGRAPH.CENTER, line=Pt(12))
                s = q.add_run(lab); s.font.superscript = True; s.italic = True; s.font.size = Pt(10)
                r = q.add_run(line); r.italic = True; r.font.size = Pt(10)
        if abstract:
            h = self._p(WD_ALIGN_PARAGRAPH.LEFT, after=8, before=36)
            self._rule(h, "top", 4)
            h.add_run("Abstract").bold = True
            ab = self._p(WD_ALIGN_PARAGRAPH.JUSTIFY, after=10)
            self._runs(ab, abstract)
        if keywords:
            k = self._p(WD_ALIGN_PARAGRAPH.LEFT, after=4 if jel else 24)
            k.add_run("Keywords:").italic = True
            k.add_run("  " + ", ".join(x.strip() for x in keywords.split(";") if x.strip()))
            last = k
            if jel:
                j = self._p(WD_ALIGN_PARAGRAPH.LEFT, after=24)
                j.add_run("JEL:").italic = True
                j.add_run("  " + ", ".join(jel))
                last = j
            self._rule(last, "bottom", 4)
        self._no_indent = True

    # ------------------------------------------------------------- structure
    def h(self, text, level=1):
        if self.retitle:
            text = self.retitle(text)
        m = HEADNUM.match(text)
        if m:
            text = f"{m.group(1)}. {m.group(2)}"
        p = self.doc.add_heading("", level=level)
        self._runs(p, text)
        self._no_indent = True
        return p

    def para(self, text, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None):
        p = self._p(WD_ALIGN_PARAGRAPH.LEFT if "http" in text else align)
        if indent and not self._no_indent:
            p.paragraph_format.first_line_indent = INDENT
        self._no_indent = False
        return self._runs(p, text, size=size)

    def runin(self, head, text):
        p = self._p(WD_ALIGN_PARAGRAPH.LEFT if "http" in text else WD_ALIGN_PARAGRAPH.JUSTIFY)
        self._runs(p, f"**{head}.** {text}")
        self._no_indent = False

    def bullets(self, items, numbered=False):
        style = "List Number" if numbered else "List Bullet"
        for it in items:
            p = self.doc.add_paragraph(style=style)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = PITCH
            self._runs(p, it)
        self._no_indent = True

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def appendix(self):
        """elsarticle continues the appendix on the same page."""
        self._no_indent = True

    # ------------------------------------------------------------ equations
    def _omml(self, latex):
        if _XSLT is None:
            raise RuntimeError("MML2OMML.XSL not found")
        return _XSLT(etree.fromstring(latex_to_mathml(latex))).getroot()

    def eq(self, latex, number=True):
        """Display equation, centred, with a right-aligned number (tab stops)."""
        p = self._p(after=6, line=1.0, before=6)
        tabs = p.paragraph_format.tab_stops
        tabs.add_tab_stop(Cm(TEXT_W / 2), alignment=1)
        tabs.add_tab_stop(Cm(TEXT_W), alignment=2)
        p.add_run("\t")
        p._p.append(self._omml(latex))
        if number:
            self.eq_n += 1
            p.add_run(f"\t({self.float_prefix}{self.eq_n})")
            return self.eq_n
        return None

    # ------------------------------------------------------------- figures
    def figure(self, path, caption, width_in=6.3):
        self.fig_n += 1
        self.citer.fig_seen.append(Path(path).stem)
        p = self._p(WD_ALIGN_PARAGRAPH.CENTER, after=4, line=1.0, before=6)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Cm(TEXT_W * min(1.0, width_in / 6.27)))
        c = self._p(WD_ALIGN_PARAGRAPH.JUSTIFY, after=14, line=Pt(12))
        r = c.add_run(f"Figure {self.float_prefix}{self.fig_n}: "); r.font.size = Pt(10)
        self._runs(c, caption, size=10)
        return self.fig_n

    # --------------------------------------------------------------- tables
    def table(self, header, rows, caption, notes=None, col_widths=None, font_size=9, bold_first_col=False):
        self.tab_n += 1
        self.citer.tab_seen.append(sys._getframe(1).f_code.co_name)   # key = name of the building function
        c = self._p(WD_ALIGN_PARAGRAPH.JUSTIFY, after=6, line=Pt(12), before=12)
        c.paragraph_format.keep_with_next = True
        r = c.add_run(f"Table {self.float_prefix}{self.tab_n}: "); r.font.size = Pt(10)
        self._runs(c, caption, size=10)
        n = len(header)
        t = self.doc.add_table(rows=1 + len(rows), cols=n)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.style = "Normal Table"
        ws = col_widths or auto_widths(header, rows)
        widths = [w * TEXT_W / sum(ws) for w in ws]
        size = font_size + 0.5
        for i, row in enumerate([header] + list(rows)):
            tr = t.rows[i]
            if i == 0:
                trPr = tr._tr.get_or_add_trPr()
                trPr.append(OxmlElement("w:tblHeader"))
            cant = OxmlElement("w:cantSplit")
            tr._tr.get_or_add_trPr().append(cant)
            for j, val in enumerate(row):
                cell = tr.cells[j]
                cell.width = Cm(widths[j])
                tcPr = cell._tc.get_or_add_tcPr()
                mar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="40" w:type="dxa"/><w:left w:w="70" w:type="dxa"/>'
                                '<w:bottom w:w="40" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tcMar>')
                tcPr.append(mar)
                # booktabs rules: heavy top, light below the header, heavy bottom
                b = []
                if i == 0:
                    b += ['<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>',
                          '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>']
                if i == len(rows):
                    b.append('<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>')
                if b:
                    tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}>{"".join(b)}</w:tcBorders>'))
                pp = cell.paragraphs[0]
                pp.paragraph_format.line_spacing = 1.0
                pp.paragraph_format.space_after = Pt(0)
                if i < len(rows):
                    pp.paragraph_format.keep_with_next = True   # keep the table on one page
                txt = split_cell(val) if (i > 0 and j > 0) else str(val)
                self._runs(pp, txt, size=size, bold_all=(i == 0 or (bold_first_col and j == 0)))
                if j > 0 and not col_widths:
                    pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                else:
                    pp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if notes:
            nn = self._p(WD_ALIGN_PARAGRAPH.LEFT, after=12, line=1.0, before=4)
            self._runs(nn, notes, size=8.5)
        else:
            self._p(after=6, line=1.0)
        return self.tab_n

    # ------------------------------------------------------------ back matter
    def references(self, entries):
        """entries: list of formatted references (with *italic* markup) in citation order."""
        for k, txt in enumerate(entries, start=1):
            p = self._p(WD_ALIGN_PARAGRAPH.JUSTIFY, after=4)
            if self.authoryear:      # Harvard list: alphabetical, hanging indent, no numbers
                p.paragraph_format.left_indent = Cm(0.6)
                p.paragraph_format.first_line_indent = Cm(-0.6)
                self._runs(p, txt, size=11, cite=False)
                continue
            p.paragraph_format.left_indent = Cm(1.1)
            p.paragraph_format.first_line_indent = Cm(-1.1)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(1.1))
            self._runs(p, f"[{k}]\t" + txt, size=11, cite=False)

    def save(self, path):
        self.doc.save(str(path))
