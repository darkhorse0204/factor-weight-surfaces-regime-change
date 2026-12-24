"""Numbered citations for the template style.

The text modules cite in author-year form ("(Chipman et al., 2010)", "Liu and Yeh (2017)").
`Citer.convert` replaces every resolvable citation by a marker ⟦key1,key2⟧ and numbers the
references in order of first citation, as in the LaTeX template (thebibliography + cite package).
Each builder then renders the marker: Word as "[3, 5–7]", LaTeX as "~\\cite{key1,key2}".
`format_reference` turns the APA strings of references.py into the template's reference style.
"""
from __future__ import annotations

import re

from references import REFS

NAME = r"(?:de |van |von )?[A-Z][\w'\-]+"
AUTH = rf"{NAME}(?: et al\.| (?:and|&) {NAME})?"
YEARS = r"\d{4}[a-z]?(?:,\s*\d{4}[a-z]?)*"
SEG = re.compile(rf"^(?P<pre>(?:e\.g\.,?|see|cf\.)\s+)?(?P<auth>{AUTH}),\s+(?P<years>{YEARS})$")
NARR = re.compile(rf"(?P<auth>{AUTH})\s+\((?P<years>{YEARS})\)")
PAREN = re.compile(r"\(([^()]*)\)")
MARK = re.compile(r"⟦([^⟧]+)⟧")


def _first_surname(ref):
    head = ref.split(" (")[0]
    return head.split(",")[0].strip()


def _year(ref):
    return re.search(r"\((\d{4})[a-z]?\)", ref).group(1)


LOOKUP = {}
for _k, _t, _d in REFS:
    _s = _first_surname(_t)
    LOOKUP.setdefault((_s, _year(_t)), []).append(_k)
    LOOKUP.setdefault((_s.split()[-1], _year(_t)), []).append(_k)
    if "-" in _s:
        LOOKUP.setdefault((_s.split("-")[-1], _year(_t)), []).append(_k)
DUPLICATES = {k: v for k, v in LOOKUP.items() if len(set(v)) > 1}
assert not DUPLICATES, DUPLICATES
LOOKUP = {k: v[0] for k, v in LOOKUP.items()}


def _keys(auth, years):
    first = auth.split(" et al.")[0]
    first = re.split(r" (?:and|&) ", first)[0].strip()
    out = []
    for y in re.split(r",\s*", years):
        y = y[:4]
        k = LOOKUP.get((first, y)) or LOOKUP.get((first.split()[-1], y))
        if k is None:
            return None
        out.append(k)
    return out


class Citer:
    def __init__(self):
        self.order: list[str] = []
        self.unresolved: list[str] = []
        self.figs: dict[str, int] = {}      # figure file stem -> number (from the dry run)
        self.fig_seen: list[str] = []       # figure stems in document order
        self.tabs: dict[str, int] = {}      # table key (name of the function that builds it) -> number
        self.tab_seen: list[str] = []       # table keys in document order
        self.authoryear = False             # True: keep author-year text, only record which works are cited
        self.ia: dict[str, str] = {}        # ⟨IA:key⟩ -> label of a table/figure in the Internet Appendix
        self.text_map: list = []            # (regex, replacement) applied first, e.g. section renumbering

    def number(self, key):
        if key not in self.order:
            self.order.append(key)
        return self.order.index(key) + 1

    def _mark(self, keys):
        for k in keys:
            self.number(k)
        return "⟦" + ",".join(keys) + "⟧"

    def convert(self, text: str) -> str:
        for pat, repl in self.text_map:
            text = re.sub(pat, repl, text)
        text = re.sub(r"⟨IA:([\w\-]+)⟩", lambda m: self.ia.get(m.group(1), "IA.?"), text)
        # figure references written as ⟨file_stem⟩ in the text modules
        text = re.sub(r"⟨([\w\-]+)⟩", lambda m: str(self.figs.get(m.group(1), self.tabs.get(m.group(1), "?"))), text)
        if self.authoryear:
            self._marks(text)          # records the cited works; the author-year text itself is kept
            # Elsevier Harvard style writes "and" between two authors inside parenthetical citations
            return re.sub(r"(\b[A-Z][\w\-’'ö]+) & ([A-Z][\w\-’'ö]+)(?=,? (?:\d{4}|et al))", r"\1 and \2", text)
        return self._marks(text)

    def _marks(self, text: str) -> str:
        def paren(m):
            segs = [s.strip() for s in m.group(1).split(";")]
            parsed = []
            for s in segs:
                mm = SEG.match(s)
                keys = _keys(mm.group("auth"), mm.group("years")) if mm else None
                parsed.append((s, mm, keys))
            if not any(k for _, _, k in parsed):
                return m.group(0)
            # numbering follows the order inside the parentheses
            if all(k and not mm.group("pre") for _, mm, k in parsed):
                return self._mark([k for _, _, ks in parsed for k in ks])
            out, pending = [], []
            for s, mm, ks in parsed:
                if ks:
                    pre = mm.group("pre") or ""
                    if pre:
                        if pending:
                            out.append(self._mark(pending)); pending = []
                        out.append(pre + self._mark(ks))
                    else:
                        pending += ks
                else:
                    if pending:
                        out.append(self._mark(pending)); pending = []
                    out.append(s)
            if pending:
                out.append(self._mark(pending))
            return "(" + "; ".join(out) + ")"

        text = PAREN.sub(paren, text)

        def narr(m):
            keys = _keys(m.group("auth"), m.group("years"))
            if keys is None:
                return m.group(0)
            return m.group("auth") + " " + self._mark(keys)

        text = NARR.sub(narr, text)
        for left in re.findall(rf"{AUTH},?\s+\(?\d{{4}}\)?", text):
            if re.search(r"\d{4}", left) and not re.match(r"^(Section|Table|Fig|Figure|In|From|Since|July|June|January|February|March|April|May|August|September|October|November|"
                                                          r"December|Between|CRSP|The|P\d)\b", left):
                self.unresolved.append(left)
        return text

    def numbers_text(self, keys):
        """'[3, 5–7]' with ranges of three or more compressed, as the cite package does."""
        nums = sorted({self.number(k) for k in keys})
        parts, i = [], 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            if j - i >= 2:
                parts.append(f"{nums[i]}–{nums[j]}")
            else:
                parts += [str(n) for n in nums[i:j + 1]]
            i = j + 1
        return "[" + ", ".join(parts) + "]"


# ------------------------------------------------------------------ reference formatting
JOURNAL = re.compile(r"^(?P<j>[^,]+?), (?P<vol>\d+)(?:\((?P<iss>[^)]+)\))?, (?P<pages>[\w\-–]+)\.$")


def _authors(head):
    head = head.replace("& ", "")
    tok = [t.strip() for t in head.split(", ")]
    names = []
    i = 0
    while i < len(tok):
        sur = tok[i]
        ini = tok[i + 1] if i + 1 < len(tok) else ""
        if ini and re.fullmatch(r"(?:[A-Z][a-z]?\.(?:[ \-]?[A-Z][a-z]?\.)*)", ini):
            names.append((ini.replace(" ", ""), sur))
            i += 2
        else:
            names.append(("", sur))
            i += 1
    return names


def parse_reference(text, doi):
    m = re.match(r"^(?P<auth>.+?) \((?P<year>\d{4})\)\. (?P<rest>.*)$", text)
    eds = False
    auth = m.group("auth")
    eds = auth.endswith("(Eds.).") or auth.endswith("(Eds.)")
    if eds:
        auth = re.sub(r"\s*\(Eds\.\)\.?$", "", auth)
    authors, year, rest = _authors(auth), m.group("year"), m.group("rest")
    url = None
    mu = re.search(r" (https?://\S+?)(?: \((.*)\))?\.?$", rest)
    note = None
    if mu:
        url, note = mu.group(1), mu.group(2)
        rest = rest[:mu.start()].rstrip()
    cands = [k.end() for k in re.finditer(r"[.?!] ", rest)]
    for c in cands:
        title, cont = rest[:c].strip(), rest[c:].strip()
        jm = JOURNAL.match(cont)
        if jm and ". " not in jm.group("j") and "? " not in jm.group("j"):
            return dict(kind="article", eds=eds, authors=authors, year=year, title=title.rstrip("."), journal=jm.group("j"),
                        vol=jm.group("vol"), iss=jm.group("iss"), pages=jm.group("pages"), doi=doi, url=url, note=note)
    if cands:
        c = cands[-1] if cont_is_publisher(rest[cands[-1]:]) else cands[0]
        title, cont = rest[:c].strip(), rest[c:].strip()
        return dict(kind="book", eds=eds, authors=authors, year=year, title=title.rstrip("."), publisher=cont.rstrip("."),
                    doi=doi, url=url, note=note)
    return dict(kind="misc", eds=eds, authors=authors, year=year, title=rest.rstrip("."), doi=doi, url=url, note=note)


def cont_is_publisher(s):
    return not re.search(r"\d", s)


def _join_names(names, sep_tie):
    out = [f"{i}{sep_tie}{s}" if i else s for i, s in names]
    if len(out) == 1:
        return out[0]
    if len(out) == 2:
        return f"{out[0]} and {out[1]}"
    return ", ".join(out[:-1]) + ", and " + out[-1]


def format_reference(text, doi, style="latex", esc=lambda s: s):
    """Return the reference in the template style.
    style='latex' -> LaTeX source (\\newblock layout); style='docx' -> text with *italic* markup."""
    r = parse_reference(text, doi)
    for f in ("title", "journal", "publisher", "note", "pages", "iss"):
        if r.get(f):
            r[f] = esc(r[f])
    r["authors"] = [(esc(i), esc(s)) for i, s in r["authors"]]
    tie = "~" if style == "latex" else " "
    names = _join_names(r["authors"], tie) + (", editors" if r.get("eds") else "")
    stop = lambda t: t if t[-1] in "?!" else t + "."
    it = (lambda s: "{\\em " + s + "}") if style == "latex" else (lambda s: "*" + s + "*")
    dash = "--" if style == "latex" else "–"
    if r["kind"] == "article":
        loc = r["vol"] + (f"({r['iss']})" if r["iss"] else "") + ":" + r["pages"].replace("-", dash).replace("–", dash)
        body = [stop(r['title']), f"{it(r['journal'])}, {loc}, {r['year']}."]
    elif r["kind"] == "book":
        body = [it(r['title']) + ("" if r['title'][-1] in "?!" else "."), f"{r['publisher']}, {r['year']}."]
    else:
        body = [f"{r['title']}, {r['year']}."]
    link = f"https://doi.org/{r['doi']}" if r["doi"] else r["url"]
    tail = []
    if r.get("note"):
        tail.append(r["note"][0].upper() + r["note"][1:] + ".")
    if style == "latex":
        s = f"{names}.\n\\newblock " + "\n\\newblock ".join(body + tail)
        if link:
            s += f"\n\\newblock \\url{{{link}}}"
        return s
    return " ".join([names + "."] + body + tail + ([link] if link else []))


def format_reference_els(text, doi, latex=True, esc=lambda s: s):
    """Elsevier numbered style (elsarticle-num): 'A. Ang, R.J. Hodrick, Title, Journal 61 (1) (2006) 259-299. doi:...'."""
    r = parse_reference(text, doi)
    for f in ("title", "journal", "publisher", "note", "pages", "iss"):
        if r.get(f):
            r[f] = esc(r[f])
    tie = "~" if latex else "\u00a0"
    names = ", ".join(f"{esc(i)}{tie}{esc(s)}" if i else esc(s) for i, s in r["authors"])
    if r.get("eds"):
        names += " (Eds.)"
    dash = "--" if latex else "–"
    if r["kind"] == "article":
        loc = f"{r['vol']}" + (f" ({r['iss']})" if r["iss"] else "") + f" ({r['year']}) " + r["pages"].replace("-", dash).replace("–", dash)
        body = f"{names}, {r['title']}, {r['journal']} {loc}."
    elif r["kind"] == "book":
        body = f"{names}, {r['title']}, {r['publisher']}, {r['year']}."
    else:
        body = f"{names}, {r['title']}, {r['year']}."
    if r.get("note"):
        body += " " + r["note"][0].upper() + r["note"][1:] + "."
    if r["doi"]:
        body += (f" \\href{{https://doi.org/{r['doi']}}}{{doi:\\nolinkurl{{{r['doi']}}}}}." if latex else f" doi:{r['doi']}.")
    elif r["url"]:
        body += (f" URL: \\url{{{r['url']}}}." if latex else f" URL: {r['url']}.")
    return body


def format_reference_harv(text, doi, latex=True, esc=lambda s: s):
    """Elsevier author-year style (elsarticle-harv). Returns (natbib label, sort key, formatted entry)."""
    r = parse_reference(text, doi)
    surn = [s for _, s in r["authors"]]
    for f in ("title", "journal", "publisher", "note", "pages", "iss"):
        if r.get(f):
            r[f] = esc(r[f])
    tie = "~" if latex else "\u00a0"
    names = ", ".join(f"{esc(s)}, {esc(i)}" if i else esc(s) for i, s in r["authors"])
    if r.get("eds"):
        names += " (Eds.)"
    dash = "--" if latex else "–"
    stop = lambda s: s if s[-1:] in "?!." else s + "."
    if r["kind"] == "article":
        loc = f"{r['vol']}" + (f" ({r['iss']})" if r["iss"] else "") + ", " + r["pages"].replace("-", dash).replace("–", dash)
        body = f"{names}, {r['year']}. {stop(r['title'])} {r['journal']} {loc}."
    elif r["kind"] == "book":
        body = f"{names}, {r['year']}. {stop(r['title'])} {r['publisher']}."
    else:
        body = f"{names}, {r['year']}. {stop(r['title'])}"
    if r.get("note"):
        body += " " + r["note"][0].upper() + r["note"][1:] + "."
    if r["doi"]:
        body += (f" \\href{{https://doi.org/{r['doi']}}}{{doi:\\nolinkurl{{{r['doi']}}}}}." if latex else f" doi:{r['doi']}.")
    elif r["url"]:
        body += (f" URL: \\url{{{r['url']}}}." if latex else f" URL: {r['url']}.")
    if len(surn) == 1:
        short = surn[0]
    elif len(surn) == 2:
        short = f"{surn[0]} and {surn[1]}"
    else:
        short = f"{surn[0]} et{tie}al."
    label = f"{esc(short)}({r['year']})"
    return label, (surn[0].lower(), r["year"], r["title"].lower()), body


def format_reference_nature(text, doi):
    """Nature Portfolio style (Scientific Reports): 'Liu, Y.-C. & Yeh, I.-C. Title. *Journal* **28**, 521–535 (2017).'
    More than five authors: first author et al. Returns text with *italic* and **bold** markup for the Word builder."""
    r = parse_reference(text, doi)
    au = [f"{s}, {i}" if i else s for i, s in r["authors"]]
    if len(au) > 5:
        names = au[0] + " et al."
    elif len(au) > 1:
        names = ", ".join(au[:-1]) + " & " + au[-1]
    else:
        names = au[0]
    if r.get("eds"):
        names += " (eds)"
    stop = lambda s: s if s[-1:] in "?!." else s + "."
    if r["kind"] == "article":
        pages = r["pages"].replace("-", "–")
        body = f"{names} {stop(r['title'])} *{r['journal']}* **{r['vol']}**, {pages} ({r['year']})."
    elif r["kind"] == "book":
        body = f"{names} *{r['title']}* ({r['publisher']}, {r['year']})."
    else:
        body = f"{names} {r['title']} ({r['year']})."
    if r.get("note"):
        body += " " + r["note"][0].upper() + r["note"][1:] + "."
    if r["doi"]:
        body += f" https://doi.org/{r['doi']}"
    elif r["url"]:
        body += f" {r['url']}"
    return body


def split_cell(v):
    """Numeric cells such as '0.19 (p = 0.123)' or '-0.15 [-0.22, -0.07]' are set on two lines."""
    v = str(v)
    if " / " in v and len(v) > 12:
        return v.replace(" / ", " /\n")
    m = re.search(r" (?=[(\[])", v)
    if m and re.match(r"^[\d\u2212\-.<>= %]+$", v[:m.start()]):
        return v[:m.start()] + "\n" + v[m.end():]
    return v


def auto_widths(header, rows):
    """Relative column widths from content: longest header word vs. longest body line, clamped."""
    strip = lambda v: re.sub(r"[*^_{}]", "", str(v))
    w = []
    for j in range(len(header)):
        hw = max((len(t) for t in strip(header[j]).split()), default=4) + 1
        body = max((len(line) for r in rows for line in strip(split_cell(r[j]) if j else r[j]).split("\n")), default=4)
        lo, hi = (8, 18) if j == 0 else (5, 16)
        w.append(min(hi, max(lo, hw, min(body, hi))))
    return w
