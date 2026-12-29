from __future__ import annotations

import re
from typing import Optional

from .schema import Evidence

CITY_ALIASES = {
    "munich": "München", "cologne": "Köln", "nuremberg": "Nürnberg", "hanover": "Hannover",
    "dusseldorf": "Düsseldorf", "brunswick": "Braunschweig", "vienna": "Wien", "zurich": "Zürich",
}
_KEEP_HYPHEN = {"baden-baden", "garmisch-partenkirchen", "villingen-schwenningen", "castrop-rauxel",
                "ludwigshafen-rhein"}


def clean_text(text: str) -> str:
    """Length-preserving normalisation so evidence offsets stay valid for the original text."""
    return (text.replace("\xa0", " ").replace("\u202f", " ").replace("\u2009", " ")
            .replace("\r\n", "\n ").replace("\r", "\n"))  # '\r\n' -> 2 chars: '\n' + ' '


def normalize_city(raw: str) -> str:
    s = raw.strip(" ,.;:()")
    low = s.lower()
    if "-" in s and low not in _KEEP_HYPHEN:
        s = s.split("-")[0]  # Köln-Ehrenfeld -> Köln, Berlin-Mitte -> Berlin
    return CITY_ALIASES.get(s.lower(), s)


def city_key(raw: str) -> str:
    """Comparison key used by the eval: lowercase, 'Frankfurt am Main' == 'Frankfurt'."""
    s = normalize_city(raw).lower()
    s = re.sub(r"\s+(am main|a\. ?m\.|am rhein|an der \w+)$", "", s)
    return s


def span(text: str, start: int, end: int) -> Evidence:
    return Evidence(text=text[start:end], start=start, end=end)


def find_evidence(text: str, quote: Optional[str]) -> Optional[Evidence]:
    """Locate an LLM-provided quote in the text (whitespace/case tolerant). None if not found."""
    if not quote or not quote.strip():
        return None
    q = quote.strip()
    i = text.find(q)
    if i >= 0:
        return span(text, i, i + len(q))
    pat = r"\s+".join(re.escape(w) for w in q.split())
    m = re.search(pat, text, re.I)
    return span(text, m.start(), m.end()) if m else None
