"""High-precision rule layer: regex + context heuristics for German and English postings.

All matching runs on the (length-preserving) cleaned text, so evidence offsets are valid for the
original input. Confidence values are hand-set heuristics, not calibrated probabilities.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Optional

from .schema import (Evidence, FieldResult, Hours, LanguageReq, Salary)
from .util import normalize_city, span

# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
I = re.I
SEP = r"(?:[-–—]|bis(?:\s+zu)?|to|und|and)"


def _res(value, conf, evidence) -> FieldResult:
    return FieldResult(value=value, confidence=round(conf, 2), source="rule", evidence=evidence)


def _title(text: str) -> tuple[str, int]:
    """First non-empty line = posting title (documented assumption)."""
    m = re.search(r"\S[^\n]*", text)
    if not m:
        return "", 0
    return m.group(0)[:160], m.start()


# ----------------------------------------------------------------------------------------------
# role type
# ----------------------------------------------------------------------------------------------
_SPECIFIC = {
    "dual_studium": r"Duale[rs]?\s+(?:Studium|Studiengang)|Dual\s+Study|Duales\b|Dual\s+Student",
    "ausbildung": r"\bAusbildung(?!s(?:vergütung|beginn|zeit))|Auszubildende\w*|\bAzubi|Apprentice\w*|Berufsausbildung",
    "abschlussarbeit": (r"(?:Master|Bachelor|Abschluss|Diplom)(?:-\s*/\s*(?:Master|Bachelor)|-\s+(?:oder|und)\s+"
                        r"(?:Master|Bachelor)|-)?arbeit|(?:Master|Bachelor|Diploma)(?:['’]s)?\s+Thesis|\bThesis\b"),
    "werkstudent": r"Werkstudent\w*|Working\s+Student|Student\s+Assistant\s*\(Working",
    "praktikum": r"Praktikum|Praktikant\w*|Pflichtpraktikum|Internship|(?-i:\bIntern\b)",
    "minijob": r"Mini-?\s?Job|geringfügig\w*\s+(?:Beschäftigung|entlohnt)",
    "freelance": r"Freiberuf\w+|Freelanc\w+|Freie\s+Mitarbeit|\bContractor\b",
    "trainee": r"\bTrainee\w*|Graduate\s+(?:Trainee\s+)?Programme?|Volontariat|Volontär\w*",
}
_GENERAL = {
    "teilzeit": r"Teilzeit\w*|Part[- ]?time",
    "vollzeit": r"Vollzeit\w*|Full[- ]?time",
}
_VOLL_ODER_TEIL = re.compile(r"Voll-\s*(?:/|oder|und|bzw\.?)\s*Teilzeit|Vollzeit\s*(?:/|oder|und)\s*Teilzeit"
                             r"|Full[- ]?time\s*(?:/|or|and)\s*Part[- ]?time", I)
_EXPERIENCE_CTX = re.compile(
    r"(?:erfahrung|praxis|durch|z\.\s?b\.|e\.g\.|bereits|absolviert|gesammelt|experience|previous|prior|"
    r"worked|erste[rn]?|vorherig|nach\s+(?:dem|einem)|statt|kein[e]?|not\s+an?|no)\W*(?:\w+\W+){0,3}$", I)
_LABEL = re.compile(r"(?:Anstellungsart|Beschäftigungsart|Art\s+der\s+Anstellung|Vertragsart|Employment\s+type|"
                    r"Contract\s+type|Job\s+type)\s*:\s*([^\n,;|]{3,40})", I)


def _compile(d):
    return {k: re.compile(v, I) for k, v in d.items()}


_SPEC_RE, _GEN_RE = _compile(_SPECIFIC), _compile(_GENERAL)


def extract_role_type(text: str) -> FieldResult:
    title, toff = _title(text)
    # 1) title: earliest specific type wins
    hits = []
    for k, rx in _SPEC_RE.items():
        m = rx.search(title)
        if m:
            hits.append((m.start(), k, m))
    if hits:
        _, k, m = min(hits, key=lambda h: h[0])
        return _res(k, 0.95, [span(text, toff + m.start(), toff + m.end())])
    # 2) title: general types
    gen = [(m.start(), k, m) for k, rx in _GEN_RE.items() if (m := rx.search(title))]
    vt = _VOLL_ODER_TEIL.search(title)
    if vt:
        return _res("vollzeit", 0.6, [span(text, toff + vt.start(), toff + vt.end())])
    if gen:
        _, k, m = min(gen, key=lambda h: h[0])
        return _res(k, 0.92, [span(text, toff + m.start(), toff + m.end())])
    # 3) explicit label field in body
    lab = _LABEL.search(text)
    if lab:
        for k, rx in {**_SPEC_RE, **_GEN_RE}.items():
            if rx.search(lab.group(1)):
                return _res(k, 0.9, [span(text, lab.start(1), lab.end(1))])
    # 4) body: specific types not in an "experience" context
    best = None
    for k, rx in _SPEC_RE.items():
        for m in rx.finditer(text):
            before = text[max(0, m.start() - 45):m.start()]
            if _EXPERIENCE_CTX.search(before):
                continue
            if k == "ausbildung" and re.search(r"abgeschlossen|completed|vocational|Berufs", text[max(0, m.start() - 30):m.end() + 10], I):
                continue  # "abgeschlossene Ausbildung" = requirement, not the offer
            if best is None or m.start() < best[0]:
                best = (m.start(), k, m)
            break
    if best:
        return _res(best[1], 0.62, [span(text, best[2].start(), best[2].end())])
    # 5) body: general types
    vt = _VOLL_ODER_TEIL.search(text)
    gen = [(m.start(), k, m) for k, rx in _GEN_RE.items() if (m := rx.search(text))]
    if vt and (not gen or vt.start() <= min(g[0] for g in gen)):
        return _res("vollzeit", 0.6, [span(text, vt.start(), vt.end())])
    if gen:
        _, k, m = min(gen, key=lambda h: h[0])
        return _res(k, 0.8, [span(text, m.start(), m.end())])
    return FieldResult.empty()


# ----------------------------------------------------------------------------------------------
# hours per week
# ----------------------------------------------------------------------------------------------
_H = r"\d{1,2}(?:[.,]\d)?"
_HRANGE = rf"(?P<a>{_H})(?:\s*(?:[-–—]|bis(?:\s+zu)?|to|und|and)\s*(?P<b>{_H}))?"
_UNIT = r"(?:Stunden|Std\.?|h|hrs?\.?|hours?)"
_HOURS_PATTERNS = [
    (0.93, re.compile(rf"{_HRANGE}\s*{_UNIT}\s*(?:/\s*|\s+(?:pro|je|per|a|in\s+der|die)\s+)(?:Woche|Wo\b\.?|week|wk\b\.?)", I)),
    (0.93, re.compile(rf"{_HRANGE}\s*(?:Wochenstunden|Stunden\s+(?:wöchentlich|pro\s+Woche)|hours\s+weekly)", I)),
    (0.88, re.compile(rf"(?:Wochenarbeitszeit|wöchentliche\s+Arbeitszeit|Arbeitszeit|Working\s+hours|Hours)\s*(?::|von|of|is|beträgt)?\s*"
                      rf"(?:ca\.?|etwa|ungefähr|bis\s+zu|max\.?|ab)?\s*{_HRANGE}\s*{_UNIT}", I)),
    (0.9, re.compile(rf"(?P<a>{_H})(?P<b>)\s*-?\s*(?:Stunden|Std)-?\s*Woche", I)),
    (0.85, re.compile(rf"(?:Vollzeit|Full[- ]?time)\s*\(\s*{_HRANGE}\s*{_UNIT}\s*\)", I)),
]


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def extract_hours(text: str) -> FieldResult:
    found: list[tuple[int, float, Hours, Evidence]] = []
    for conf, rx in _HOURS_PATTERNS:
        for m in rx.finditer(text):
            a = _num(m.group("a"))
            b = _num(m.group("b")) if m.group("b") else a
            if a > b:
                a, b = b, a
            if not (1 <= b <= 60):
                continue
            found.append((m.start(), conf, Hours(min=a, max=b), span(text, m.start(), m.end())))
    if not found:
        return FieldResult.empty()
    found.sort(key=lambda f: f[0])
    _, conf, val, ev = found[0]
    if any((f[2].min, f[2].max) != (val.min, val.max) for f in found[1:]):
        conf -= 0.08  # several different weekly-hour figures (e.g. term-time vs. semester break)
    return _res(val, conf, [ev])


# ----------------------------------------------------------------------------------------------
# salary
# ----------------------------------------------------------------------------------------------
_CUR = r"(?:€|EUR\b|Euro\b)"
_NUM = r"\d{1,3}(?:[.,’']\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?"
_AMT = re.compile(
    rf"(?P<c1>{_CUR}\s?)?(?P<a1>{_NUM})(?P<k1>\s?k\b)?(?P<c2>\s?{_CUR}(?!\d))?"
    rf"(?:\s*(?P<sep>[-–—]|bis|to|und|and)\s*(?P<c3>{_CUR}\s?)?(?P<a2>{_NUM})(?P<k2>\s?k\b)?(?P<c4>\s?{_CUR})?)?", I)
_BIG = re.compile(r"\s?(?:M\b|Mio|Mrd|Mill|million|billion|bn\b)", I)
_FUNDING_CTX = re.compile(r"finanzierung|funding|raised|series\s+[a-d]|umsatz|revenue|investition|investment|"
                          r"budget|valuation|bewertung|bonus|prämie|gutschein|zuschuss|zuschläge?", I)
_PAY_CUE = re.compile(r"gehalt|vergütung|vergütet|verdien|lohn|brutto|netto|salary|\bpay\b|compensation|\brate\b|"
                      r"stipend|bezahl|entgelt|wir\s+zahlen|we\s+pay|stundensatz|tagessatz|honorar|\bgross\b|"
                      r"einstiegsgehalt|tarif", I)
_PERIODS = [
    ("hour", re.compile(r"(?:/|\bpro\b|\bje\b|\bper\b|\ban\b|\ba\b)\s*(?:Std\b\.?|Stunde\w*|h\b|hrs?\b|hour|hr\b)|stundenlohn|stundensatz|"
                        r"\bhourly\b|\bper\s+hour\b|/\s*hr\b", I)),
    ("day", re.compile(r"tagessatz|(?:/|\bpro\b|\bper\b|\bje\b)\s*(?:Tag\b|day\b)|day\s+rate|\bdaily\b|\btäglich", I)),
    ("month", re.compile(r"monatlich|(?:/|\bpro\b|\bper\b|\bim\b|\bje\b)\s*(?:Monat\w*|month|mo\b)|monatsgehalt|\bmonthly\b|"
                         r"\ba\s+month\b|gross/month", I)),
    ("year", re.compile(r"p\.\s?a\b|jährlich|(?:/|\bpro\b|\bper\b|\bim\b|\bje\b)\s*(?:Jahr\b|year|annum)|jahresgehalt|jahresbrutto|"
                        r"jahresgrundgehalt|\bannual\w*|\bper\s+annum\b|jahresverdienst", I)),
]
_MERGE_NOISE = re.compile(r"\b(?:brutto|netto|gross|im|pro|monat\w*|jahr\w*|year|month\w*|lehrjahr|\w*jahr|ausbildungsjahr|"
                          r"ausbildungsvergütung|jeweils|bis|zu|to|und|and|oder|or|bzw)\b|[\d.():,;/\-–]", I)


def parse_amount(s: str, k: bool = False) -> float:
    s = s.strip().replace("’", ".").replace("'", ".")
    if "." in s and "," in s:
        dec = "." if s.rfind(".") > s.rfind(",") else ","
        thou = "," if dec == "." else "."
        s = s.replace(thou, "").replace(dec, ".")
    elif "." in s or "," in s:
        sep = "." if "." in s else ","
        parts = s.split(sep)
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3):
            s = s.replace(sep, "")  # thousands separator
        else:
            s = s.replace(sep, ".")
    v = float(s)
    return v * 1000 if k else v


_LABEL_PERIODS = [
    ("hour", re.compile(r"stundenlohn|stundensatz|hourly|per\s+hour", I)),
    ("day", re.compile(r"tagessatz|day\s+rate|daily", I)),
    ("month", re.compile(r"monatsgehalt|monthly|monatlich", I)),
    ("year", re.compile(r"jahresgehalt|jahresbrutto|jahresgrundgehalt|annual\w*|jahresverdienst", I)),
]


def _period_near(text: str, start: int, end: int) -> tuple[Optional[str], int]:
    """(period, evidence_end): evidence_end grows to cover a period phrase that follows the amount."""
    after = text[end:end + 34]
    cut = re.search(r"\.\s+[A-ZÄÖÜ]|\n", after)
    if cut:
        after = after[:cut.start()]
    for name, rx in _PERIODS:
        m = rx.search(after)
        if m:
            return name, end + m.end()
    before = text[max(0, start - 26):start]
    cut = list(re.finditer(r"\.\s+|\n", before))
    if cut:
        before = before[cut[-1].end():]
    for name, rx in _LABEL_PERIODS:  # before the amount only explicit labels count ("Stundenlohn: 13 €")
        if rx.search(before):
            return name, end
    return None, end


def extract_salary(text: str) -> FieldResult:
    toks = []
    for m in _AMT.finditer(text):
        if not any(m.group(g) for g in ("c1", "c2", "c3", "c4")):
            continue
        if _BIG.match(text, m.end()):
            continue
        a1 = parse_amount(m.group("a1"), bool(m.group("k1")))
        a2 = parse_amount(m.group("a2"), bool(m.group("k2"))) if m.group("a2") else a1
        # "70k–90k": k on the second number applies to the first as well
        if m.group("k2") and not m.group("k1") and a1 < 1000 <= a2:
            a1 *= 1000
        lo, hi = min(a1, a2), max(a1, a2)
        if hi < 1 or hi > 1_000_000:
            continue
        ctx = text[max(0, m.start() - 70):m.start()]
        if _FUNDING_CTX.search(ctx[-45:]):
            continue
        toks.append({"s": m.start(), "e": m.end(), "lo": lo, "hi": hi})
    if not toks:
        return FieldResult.empty()
    # merge chains like "1. Jahr 1.100 €, 2. Jahr 1.200 €, 3. Jahr 1.350 €" or "€1,050 (year 1) to €1,250"
    groups = [[toks[0]]]
    for t in toks[1:]:
        prev = groups[-1][-1]
        gap = text[prev["e"]:t["s"]]
        if len(gap) <= 40 and not _MERGE_NOISE.sub("", gap).strip():
            groups[-1].append(t)
        else:
            groups.append([t])
    best = None
    for g in groups:
        s, e = g[0]["s"], g[-1]["e"]
        period, ev_end = _period_near(text, s, e)
        ctx = text[max(0, s - 80):e + 80]
        cue = bool(_PAY_CUE.search(ctx))
        if not period and not cue:
            continue
        lo, hi = min(t["lo"] for t in g), max(t["hi"] for t in g)
        inferred = False
        if not period:
            period, inferred = ("hour" if hi <= 100 else "month" if hi < 10000 else "year"), True
        conf = 0.92 if (cue and not inferred) else 0.85 if not inferred else 0.66 if cue else 0.45
        cand = (conf, -s, lo, hi, period, inferred, s, ev_end)
        if best is None or cand[:2] > best[:2]:
            best = cand
    if not best:
        return FieldResult.empty()
    conf, _, lo, hi, period, inferred, s, e = best
    return _res(Salary(min=lo, max=hi, period=period, period_inferred=inferred), conf, [span(text, s, e)])


# ----------------------------------------------------------------------------------------------
# deadline
# ----------------------------------------------------------------------------------------------
_MONTHS = {
    "januar": 1, "jänner": 1, "jan": 1, "january": 1, "februar": 2, "feb": 2, "february": 2,
    "märz": 3, "mär": 3, "maerz": 3, "march": 3, "mar": 3, "april": 4, "apr": 4, "mai": 5, "may": 5,
    "juni": 6, "jun": 6, "june": 6, "juli": 7, "jul": 7, "july": 7, "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9, "oktober": 10, "okt": 10, "october": 10, "oct": 10,
    "november": 11, "nov": 11, "dezember": 12, "dez": 12, "december": 12, "dec": 12,
}
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE_RES = [
    re.compile(r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})"),
    re.compile(r"(?<![\d.])(?P<d>\d{1,2})\.(?P<m>\d{1,2})\.(?P<y>\d{4}|\d{2})?(?!\d)"),
    re.compile(r"(?<![\d/])(?P<d>\d{1,2})/(?P<m>\d{1,2})/(?P<y>\d{4})"),
    re.compile(rf"(?<!\d)(?P<d>\d{{1,2}})(?:\.|st|nd|rd|th)?\s*(?:of\s+)?(?P<mon>{_MON})\.?(?:,?\s*(?P<y>\d{{4}}))?\b", I),
    re.compile(rf"\b(?P<mon>{_MON})\.?\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s*(?P<y>\d{{4}}))?", I),
]
_STRONG_CUE = re.compile(
    r"bewerbungsfrist|bewerbungsschluss|einsendeschluss|anmeldeschluss|application\s+deadline|deadline|closing\s+date|"
    r"apply\s+(?:by|before|until|no\s+later)|applications?\s+(?:close|are\s+due|due|must|by|until|before)|bewerb\w*[^.\n]{0,30}\bbis\b|"
    r"no\s+later\s+than|bis\s+spätestens|closes?\s+on|submit\w*[^.\n]{0,40}\bby\b|frist\b|"
    r"einreichen\s+bis|(?:unterlagen|lebenslauf|cv)[^.\n]{0,40}\bbis\b|applications?\s+(?:are\s+)?(?:accepted|received|welcome)\s+(?:until|by|before)|melde\s+dich\s+bis|bewirb\w*\s+dich\s+bis|send\s+(?:your\s+)?application\w*\s+by", I)
_NEG_CUE = re.compile(r"befristet|laufzeit|vertragsende|startdatum|start\s*date|beginn|\bstart\w*|\bab\b|\bseit\b|"
                      r"\buntil\b|runs|\bfrom\b|beginnt|ends?\s+(?:on|in)|enddatum|ende\b", I)


def _resolve(m: re.Match, today: date) -> Optional[tuple[date, bool]]:
    g = m.groupdict()
    try:
        d = int(g["d"])
        mon = int(g["m"]) if g.get("m") else _MONTHS[g["mon"].lower().rstrip(".")]
        y = g.get("y")
        had_year = bool(y)
        if y:
            yi = int(y)
            yi = yi + 2000 if yi < 100 else yi
        else:
            yi = today.year
        out = date(yi, mon, d)
        if not had_year and out < today:
            out = date(yi + 1, mon, d)
        return out, had_year
    except (ValueError, KeyError):
        return None


def extract_deadline(text: str, today: Optional[date] = None) -> FieldResult:
    today = today or date.today()
    spans = []
    for rx in _DATE_RES:
        for m in rx.finditer(text):
            if not any(m.start() < e and s < m.end() for s, e, _ in spans):
                spans.append((m.start(), m.end(), m))
    spans.sort(key=lambda t: t[0])
    prev_end = 0
    for s, e, m in spans:
        win_start = max(prev_end, s - 90, text.rfind("\n", 0, s) + 1)
        window = text[win_start:s]
        prev_end = e
        strong = list(_STRONG_CUE.finditer(window))
        if not strong:
            continue
        neg = [n for n in _NEG_CUE.finditer(window)
               if not any(st.start() <= n.start() < st.end() for st in strong)]  # "apply until" is a cue, not a contract end
        # a negative cue (contract end, start date…) closer to the date than the application cue wins
        if neg and neg[-1].start() > strong[-1].start() and not re.search(r"bewerb|apply|deadline|frist", window[neg[-1].start():], I):
            continue
        res = _resolve(m, today)
        if not res:
            continue
        d, had_year = res
        return _res(d, 0.93 if had_year else 0.85, [span(text, s, e)])
    return FieldResult.empty()


# ----------------------------------------------------------------------------------------------
# languages
# ----------------------------------------------------------------------------------------------
_W = r"(?![A-Za-zÄÖÜäöüß])"
_LANGS = {
    "German": rf"\bDeutsch(?:sprachkenntnisse|kenntnisse|sprachig\w*|-(?=\s)|{_W})|\bGerman\b",
    "English": rf"\bEnglisch(?:sprachkenntnisse|kenntnisse|sprachig\w*|-(?=\s)|{_W})|\bEnglish\b",
    "French": rf"\bFranzösisch(?:kenntnisse|-(?=\s)|{_W})|\bFrench\b",
    "Spanish": rf"\bSpanisch(?:kenntnisse|-(?=\s)|{_W})|\bSpanish\b",
    "Italian": rf"\bItalienisch(?:kenntnisse|-(?=\s)|{_W})|\bItalian\b",
    "Portuguese": rf"\bPortugiesisch(?:kenntnisse|-(?=\s)|{_W})|\bPortuguese\b",
    "Turkish": rf"\bTürkisch(?:kenntnisse|-(?=\s)|{_W})|\bTurkish\b",
    "Arabic": rf"\bArabisch(?:kenntnisse|-(?=\s)|{_W})|\bArabic\b",
    "Russian": rf"\bRussisch(?:kenntnisse|-(?=\s)|{_W})|\bRussian\b",
    "Polish": rf"\bPolnisch(?:kenntnisse|-(?=\s)|{_W})|\bPolish\b",
    "Dutch": rf"\bNiederländisch(?:kenntnisse|-(?=\s)|{_W})|\bDutch\b",
    "Chinese": rf"\bChinesisch(?:kenntnisse|-(?=\s)|{_W})|\bChinese\b|\bMandarin\b",
}
_LANG_RES = [(k, re.compile(v)) for k, v in _LANGS.items()]
_CEFR_RE = re.compile(r"(?<![A-Za-z0-9])([ABC][12])(?![A-Za-z0-9])(?:\s*[-–/]\s*([ABC][12])(?![A-Za-z0-9]))?")
_LANG_CUE = re.compile(
    r"fließend|fliessend|verhandlungssicher|kenntnis|sprich|sprech|muttersprach|niveau|\blevel\b|fluent|fluency|proficien|"
    r"\bskills?\b|speak|native|command|communicat|written|spoken|language|sprache|wort\s+und\s+schrift|erforderlich|"
    r"voraussetzung|required|mandatory|pflicht|vorteil|\bplus\b|welcome|optional|nice\s+to\s+have|erwünscht|wünschenswert|"
    r"zwingend|mindestens|mind\.|at\s+least|minimum|\bgut\w*|\bgood\b|excellent|strong|basic|grundkenntnis|needed|"
    r"beherrsch|\bsehr\b|vorausgesetzt|besser|higher|bevorzugt|preferred|ideal", I)
_NEG_AFTER = re.compile(r"^[^.;,\n]{0,30}?(?:nicht\s+(?:erforderlich|nötig|notwendig|zwingend|vorausgesetzt|verlangt)|"
                        r"not\s+(?:required|needed|necessary|mandatory)|ist\s+kein\w*\s+(?:muss|must))", I)
_NEG_BEFORE = re.compile(r"(?:\bkeine?\b|\bno\b|\bohne\b|\bwithout\b)\s+(?:\w+\s+)?$", I)
_PREFERRED = re.compile(r"vorteil|\bplus\b|welcome|nice\s+to\s+have|optional|erwünscht|wünschenswert|gern\b|ideal|"
                        r"advantage|bonus|bevorzugt|preferred|willkommen", I)
_REQUIRED = re.compile(r"erforderlich|voraussetzung|pflicht|required|mandatory|zwingend|needed|\bmuss|essential|must|"
                       r"vorausgesetzt|erwarten|expect", I)
_LEVEL_TEXT = [
    (re.compile(r"muttersprach|native", I), "native"),
    (re.compile(r"verhandlungssicher", I), "business fluent"),
    (re.compile(r"fließend|fliessend|fluent|fluently", I), "fluent"),
    (re.compile(r"grundkenntnis|basic", I), "basic"),
    (re.compile(r"sehr\s+gut|excellent|strong", I), "very good"),
    (re.compile(r"\bgut\w*|\bgood\b", I), "good"),
]
_JOINER = re.compile(r"^\s*(?:,|/|&|und|and|oder|or|sowie|bzw\.?|-)?\s*$", I)


def extract_languages(text: str) -> FieldResult:
    found: dict[str, LanguageReq] = {}
    order: list[str] = []
    offset = 0
    for line in text.split("\n"):
        _languages_in_line(text, line, offset, found, order)
        offset += len(line) + 1
    if not order:
        return FieldResult.empty()
    items = [found[k] for k in order]
    conf = 0.9 if all(i.cefr for i in items) else 0.82
    ev = [i.evidence for i in items if i.evidence]
    return _res(items, conf, ev)


def _languages_in_line(text, line, off, found, order):
    events = []
    for name, rx in _LANG_RES:
        for m in rx.finditer(line):
            events.append((m.start(), m.end(), "lang", name))
    for m in _CEFR_RE.finditer(line):
        events.append((m.start(), m.end(), "lvl", m.group(1)))
    events.sort()
    pending: list[tuple[str, int, int]] = []
    lead: Optional[tuple[str, int, int]] = None
    finished: list[tuple[str, int, int, Optional[str]]] = []

    def flush():
        for n, s, e in pending:
            finished.append((n, s, e, None))
        pending.clear()

    for s, e, kind, val in events:
        if kind == "lang":
            if pending and not _JOINER.match(line[pending[-1][2]:s]):
                flush()
            if lead and 0 <= s - lead[2] <= 28 and not re.search(r"[.;]\s", re.sub(r"\b(?:mind|min|ca)\.", "", line[lead[2]:s])):
                finished.append((val, s, e, lead[0]))
                lead = None
            else:
                pending.append((val, s, e))
        else:
            gap_ok = bool(pending) and 0 <= s - pending[-1][2] <= 30 and not re.search(
                r"[.;]\s", re.sub(r"\b(?:mind|min|ca)\.", "", line[pending[-1][2]:s]))
            if gap_ok:
                for n, ps, pe in pending:
                    finished.append((n, ps, pe, val))
                pending.clear()
                lead = None
            else:
                flush()
                lead = (val, s, e)
    flush()
    for name, s, e, lvl in finished:
        lo, hi = max(0, s - 60), min(len(line), e + 60)
        window = line[lo:hi]
        if not lvl and not _LANG_CUE.search(window):
            continue  # e.g. "German Aerospace Analytics" – a name, not a requirement
        if _NEG_BEFORE.search(line[max(0, s - 14):s]) or _NEG_AFTER.match(line[e:e + 70]):
            continue
        tail = line[e:e + 60]
        tail = re.split(r"[.;,]\s", tail)[0]
        head = re.split(r"[.;,]\s", line[max(0, s - 30):s])[-1]
        ctx = head + line[s:e] + tail
        level_text = next((lt for rx, lt in _LEVEL_TEXT if rx.search(ctx)), None)
        req = "preferred" if _PREFERRED.search(ctx) else "required" if _REQUIRED.search(ctx) else None
        ev_end = e
        if lvl:  # stretch evidence to cover the level token if it follows
            m2 = re.search(re.escape(lvl), line[e:e + 40])
            if m2:
                ev_end = e + m2.end()
        item = LanguageReq(language=name, cefr=lvl, level_text=None if lvl else level_text, requirement=req,
                           evidence=span(text, off + s, off + ev_end))
        if name not in found:
            found[name] = item
            order.append(name)
        else:
            old = found[name]
            if not old.cefr and item.cefr:
                found[name] = item
            elif not old.level_text and item.level_text and not old.cefr:
                old.level_text = item.level_text


# ----------------------------------------------------------------------------------------------
# remote policy
# ----------------------------------------------------------------------------------------------
_ONSITE = [re.compile(p, I) for p in [
    r"\bkein\w*\s+(?:Home-?\s?office|Remote\w*|mobile\w*\s+Arbeit\w*)",
    r"(?:Home-?\s?office|Remote\w*|mobile\w*\s+Arbeit\w*)\s+(?:ist\s+|sind\s+)?(?:leider\s+)?(?:nicht|kaum)\s+möglich",
    r"(?:remote|home-?\s?office|working\s+from\s+home|WFH)\s+(?:work\s+|working\s+)?(?:is\s+)?not\s+(?:possible|available|offered|an\s+option)",
    r"\bno\s+(?:remote|home-?\s?office)",
    r"Präsenzstelle|Präsenzpflicht|ausschließlich\s+(?:in\s+)?Präsenz|ausschließlich\s+vor\s+Ort|nur\s+(?:in\s+)?Präsenz",
    r"(?:findet|arbeitest\s+du|arbeiten\s+Sie|erfolgt)\s+[^.\n]{0,30}vor\s+Ort",
    r"on[- ]?site\s+only|only\s+on[- ]?site|(?:is|are)\s+on[- ]?site|on\s+site\s+only|on[- ]?site\s+(?:in|position|role)|"
    r"takes\s+place\s+on[- ]?site|work(?:ing)?\s+(?:from\s+the\s+office|on[- ]?site)",
]]
_REMOTE = [(0.92, re.compile(p, I)) for p in [
    r"(?:100\s?%|vollständig|komplett|voll|fully|completely|100\s+percent)\s+(?:im\s+)?(?:remote\w*|Home-?\s?office|von\s+zu\s+Hause)",
    r"remote[- ]first|von\s+überall\s+(?:aus\s+)?arbeiten|work\s+from\s+anywhere|work\s+fully\s+remote",
    r"Remote\s+(?:\(?100\s?%\)?)",
]] + [(0.6, re.compile(r"(?<![-\w])remote(?![-\w])", I))]
_HYBRID = [(0.9, re.compile(p, I)) for p in [
    r"hybrid\w*",
    r"(?:\d|zwei|drei|vier|two|three|four|one|eine?n?)\s+(?:Tage?|days?)\s+(?:pro\s+Woche\s+|per\s+week\s+|a\s+week\s+)?(?:im\s+|in\s+the\s+)?(?:Home-?\s?office|remote|mobil\w*|office|Büro|on-?site)",
    r"teilweise\s+(?:im\s+)?(?:remote|Home-?\s?office)",
    r"office\s+day|Präsenztage?",
]] + [(0.8, re.compile(r"mobile\w*\s+Arbeit\w*|mobile\s+work\w*", I)),
      (0.75, re.compile(r"Home-?\s?office|home\s+office|work(?:ing)?\s+from\s+home", I))]


def extract_remote(text: str) -> FieldResult:
    onsite_spans = []
    for rx in _ONSITE:
        onsite_spans += [(m.start(), m.end()) for m in rx.finditer(text)]

    def free(m):
        return not any(m.start() < e and s < m.end() for s, e in onsite_spans)

    for conf, rx in _REMOTE[:-1]:
        for m in rx.finditer(text):
            if free(m):
                return _res("remote", conf, [span(text, m.start(), m.end())])
    for conf, rx in _HYBRID:
        for m in rx.finditer(text):
            if free(m):
                return _res("hybrid", conf, [span(text, m.start(), m.end())])
    if onsite_spans:
        s, e = min(onsite_spans)
        return _res("onsite", 0.88, [span(text, s, e)])
    for conf, rx in _REMOTE[-1:]:
        m = rx.search(text)
        if m:
            return _res("remote", conf, [span(text, m.start(), m.end())])
    return FieldResult.empty()


# ----------------------------------------------------------------------------------------------
# location (cue-based only; free-text locations are left to NER)
# ----------------------------------------------------------------------------------------------
_CITY = (r"[A-ZÄÖÜ][a-zäöüßé]+(?:-[A-ZÄÖÜ][a-zäöüß]+)?(?:\s+(?:am|an\s+der)\s+[A-ZÄÖÜ][a-zäöüß]+|\s+a\.\s?M\.)?")
_STOP_CITY = {"Remote", "Hybrid", "Onsite", "Vollzeit", "Teilzeit", "Deutschland", "Germany", "Europa", "Europe", "Home",
              "Homeoffice", "Growth", "Berufserfahrung", "Praktikum", "Werkstudent", "Intern", "Internship",
              "English", "German", "Englisch", "Deutsch", "Finance", "Marketing", "Sales", "Engineering", "Logistics",
              "Analytics", "Operations", "Design", "Support", "Vertrieb", "Einkauf", "Personal", "Controlling", "Research",
              "Software", "Data", "Legal", "Recht", "Produktion", "Entwicklung", "Technik"}
_LOC_CUES = [
    (0.93, re.compile(rf"(?:Standort|Arbeitsort|Einsatzort|Dienstort|Arbeitsplatz|Location|Place\s+of\s+work|Work\s+location|"
                      rf"Office|Ort|Based\s+in|Sitz)\s*:\s*(?P<c>{_CITY})")),
    (0.9, re.compile(rf"\b(?:Sitz|Büro|Standort|Niederlassung|Office|office|site|Filiale)\s+in\s+(?P<c>{_CITY})")),
    (0.88, re.compile(rf"\b(?:am|an\s+unserem|an\s+unserer)\s+Standort\s+(?P<c>{_CITY})")),
    (0.85, re.compile(rf"\bHQ\s+(?:is\s+)?in\s+(?P<c>{_CITY})")),
    (0.85, re.compile(rf"\b\d{{5}}\s+(?P<c>{_CITY})")),
]
_TITLE_SUFFIXES = [
    re.compile(rf"\s[–—|]\s(?:[^–—|\n]*\s[–—|]\s)?(?P<c>{_CITY})\s*$"),
    re.compile(rf",\s*(?P<c>{_CITY})\s*$"),
    re.compile(rf"\((?P<c>{_CITY})\)\s*$"),
]


def extract_location(text: str) -> FieldResult:
    title, toff = _title(text)
    for rx in _TITLE_SUFFIXES:
        m = rx.search(title)
        if m and m.group("c") not in _STOP_CITY:
            return _res(normalize_city(m.group("c")), 0.9, [span(text, toff + m.start("c"), toff + m.end("c"))])
    for conf, rx in _LOC_CUES:
        for m in rx.finditer(text):
            if m.group("c") in _STOP_CITY:
                continue
            return _res(normalize_city(m.group("c")), conf, [span(text, m.start("c"), m.end("c"))])
    return FieldResult.empty()


# ----------------------------------------------------------------------------------------------
def run_rules(text: str, today: Optional[date] = None) -> dict[str, FieldResult]:
    return {
        "role_type": extract_role_type(text),
        "hours_per_week": extract_hours(text),
        "languages": extract_languages(text),
        "salary": extract_salary(text),
        "deadline": extract_deadline(text, today),
        "location": extract_location(text),
        "remote_policy": extract_remote(text),
    }
