"""NER layer: spaCy German pipeline (`de_core_news_sm`), used for location.

The stock German model only knows PER / LOC / ORG / MISC, so in this project NER contributes the
*location* field (free-text mentions such as "in Hamburg" that no cue-based rule covers).
Fine-tuning a model for further entity types is future work (see README).
"""
from __future__ import annotations

import re
from typing import Optional

from .schema import FieldResult
from .util import normalize_city, span

MODEL = "de_core_news_sm"
_NOT_CITIES = {
    "deutschland", "germany", "europa", "europe", "eu", "dach", "österreich", "schweiz", "usa", "remote", "home",
    "bundesrepublik", "bayern", "nrw", "baden-württemberg", "sachsen", "hessen", "niedersachsen", "brandenburg",
}
_LANG_WORDS = {"english", "german", "deutsch", "englisch", "french", "spanish", "französisch", "spanisch"}
MIN_CONF = 0.6
_IN_CTX = re.compile(r"(?:\bin|\bbei|\bat|\bbased\s+in|Standort|Sitz|Büro|office|\bnear|\bnahe|\bam)\s*$", re.I)


class NerLocation:
    def __init__(self, model: str = MODEL):
        self.model = model
        self.nlp = None
        self.error: Optional[str] = None
        try:
            import spacy  # noqa: WPS433
            self.nlp = spacy.load(model, disable=["lemmatizer", "morphologizer", "attribute_ruler", "parser"])
        except Exception as e:  # missing package or model: degrade gracefully
            self.error = f"{type(e).__name__}: {e}"

    @property
    def available(self) -> bool:
        return self.nlp is not None

    def extract_location(self, text: str) -> FieldResult:
        if not self.available:
            return FieldResult.empty()
        head = text[:4000]
        doc = self.nlp(head)
        best = None
        for ent in doc.ents:
            if ent.label_ != "LOC":
                continue
            raw = ent.text.strip()
            lead = re.match(r"[A-ZÄÖÜ][\wäöüß-]*(?:\s+[A-ZÄÖÜ][\wäöüß-]*)*", raw)
            if lead is None:
                continue
            raw = lead.group(0) if ":" not in raw else raw
            if ":" in raw:
                raw = raw.split(":")[-1].strip()
            if raw.isupper() or any(w in _LANG_WORDS for w in raw.lower().split()):
                continue  # acronyms (NLP, TVöD) and language names (English, German) are not cities
            if raw.lower() in _NOT_CITIES or len(raw) < 3 or not raw[0].isupper() or "\n" in raw:
                continue
            ctx = head[max(0, ent.start_char - 16):ent.start_char]
            in_header = ent.start_char < 220
            if not _IN_CTX.search(ctx):
                continue  # precision guard: only accept "in X / bei X / Standort X"-style mentions
            conf = 0.72 + (0.05 if in_header else 0.0)
            cand = (conf, -ent.start_char, raw, ent.start_char, ent.end_char)
            if best is None or cand[:2] > best[:2]:
                best = cand
        if not best:
            return FieldResult.empty()
        conf, _, raw, s, e = best
        return FieldResult(value=normalize_city(raw), confidence=round(conf, 2), source="ner", evidence=[span(text, s, e)])
