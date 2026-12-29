"""Hybrid pipeline: rules -> NER -> (optional) LLM fallback for missing / low-confidence fields."""
from __future__ import annotations

from datetime import date
from typing import Any, Optional

from . import __version__
from .llm import LLMProvider, NullProvider, get_provider
from .ner import NerLocation
from .rules import run_rules
from .schema import (CEFR_LEVELS, FIELD_NAMES, PERIODS, REMOTE_POLICIES, ROLE_TYPES, ExtractionResult, FieldResult,
                     Hours, LanguageReq, Meta, Salary)
from .util import clean_text, find_evidence, normalize_city

LLM_CONF_CAP = 0.85


class Extractor:
    """
    use_ner:        run the spaCy NER layer (location). Silently skipped if spaCy/model is missing.
    llm:            "auto" (Anthropic if ANTHROPIC_API_KEY set), None/False (never), or an LLMProvider.
    llm_threshold:  fields with value None or confidence < threshold are sent to the LLM.
    """

    def __init__(self, use_ner: bool = True, llm: Any = "auto", llm_threshold: float = 0.6,
                 today: Optional[date] = None, ner: Optional[NerLocation] = None):
        self.ner = (ner or NerLocation()) if use_ner else None
        if llm == "auto":
            self.llm: LLMProvider = get_provider()
        elif not llm:
            self.llm = NullProvider()
            self._llm_disabled = True
        else:
            self.llm = llm
        self.llm_enabled = bool(llm)
        self.threshold = llm_threshold
        self.today = today

    # ------------------------------------------------------------------
    def extract(self, text: str, today: Optional[date] = None) -> ExtractionResult:
        raw = text
        text = clean_text(raw)
        today = today or self.today or date.today()
        warnings: list[str] = []
        fields = run_rules(text, today)
        used = ["rules"]

        if self.ner is not None:
            if self.ner.available:
                used.append("ner")
                ner_loc = self.ner.extract_location(text)
                cur = fields["location"]
                if ner_loc.value and (cur.value is None):
                    fields["location"] = ner_loc
            else:
                warnings.append(f"NER unavailable ({self.ner.error}); run: python -m spacy download de_core_news_sm")

        wanted = [f for f in FIELD_NAMES if fields[f].value is None or fields[f].confidence < self.threshold]
        llm_used = False
        if self.llm_enabled and wanted:
            if self.llm.available:
                answers = self.llm.extract(text, wanted)
                if not answers and getattr(self.llm, "last_error", None):
                    warnings.append(f"LLM call failed: {self.llm.last_error}")
                for f in wanted:
                    res = _coerce(f, answers.get(f), text)
                    if res is None:
                        continue
                    cur = fields[f]
                    if cur.value is None or res.confidence > cur.confidence:
                        fields[f] = res
                        llm_used = True
                if llm_used:
                    used.append("llm")
            else:
                warnings.append("LLM fallback requested but no provider available (set ANTHROPIC_API_KEY); "
                                "missing fields stay null.")
        return ExtractionResult(
            **fields,
            meta=Meta(version=__version__, pipeline="+".join(used), ner_available=bool(self.ner and self.ner.available),
                      llm_available=bool(self.llm.available), llm_used=llm_used,
                      llm_fields_requested=wanted if (self.llm_enabled and self.llm.available) else [],
                      warnings=warnings))


# ----------------------------------------------------------------------------------------------
def _num(x) -> Optional[float]:
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def _coerce(field: str, ans: Any, text: str) -> Optional[FieldResult]:
    """Validate an LLM answer for one field, attach verified evidence. None = unusable/null."""
    if not isinstance(ans, dict) or ans.get("value") in (None, "", [], {}):
        return None
    val, quote = ans["value"], ans.get("evidence")
    conf = _num(ans.get("confidence"))
    conf = 0.6 if conf is None else max(0.0, min(conf, 1.0))
    ev = find_evidence(text, quote if isinstance(quote, str) else None)
    # unverifiable quote => the answer may be hallucinated: heavily discount
    conf = min(conf, LLM_CONF_CAP) * (1.0 if ev else 0.5)
    evidence = [ev] if ev else []
    try:
        if field == "role_type":
            v = str(val).lower().strip()
            if v not in ROLE_TYPES:
                return None
        elif field == "hours_per_week":
            lo, hi = _num(val.get("min")), _num(val.get("max"))
            if lo is None or hi is None or not (0 < lo <= hi <= 60):
                return None
            v = Hours(min=lo, max=hi)
        elif field == "salary":
            lo, hi = _num(val.get("min")), _num(val.get("max"))
            if lo is None or hi is None or lo > hi or hi <= 0:
                return None
            period = val.get("period") if val.get("period") in PERIODS else None
            v = Salary(min=lo, max=hi, period=period, period_inferred=False)
        elif field == "deadline":
            v = date.fromisoformat(str(val)[:10])
        elif field == "location":
            v = normalize_city(str(val))
            if not v or len(v) > 40:
                return None
        elif field == "remote_policy":
            v = str(val).lower().strip()
            if v not in REMOTE_POLICIES:
                return None
        elif field == "languages":
            items = []
            for it in val:
                lang = str(it.get("language", "")).strip().title()
                if not lang:
                    continue
                cefr = it.get("cefr") if it.get("cefr") in CEFR_LEVELS else None
                lev = it.get("evidence")
                items.append(LanguageReq(language=lang, cefr=cefr, level_text=it.get("level_text") if not cefr else None,
                                         evidence=find_evidence(text, lev) if isinstance(lev, str) else None))
            if not items:
                return None
            v = items
            evidence = [i.evidence for i in items if i.evidence] or evidence
        else:
            return None
    except (AttributeError, TypeError, ValueError):
        return None
    return FieldResult(value=v, confidence=round(conf, 2), source="llm", evidence=evidence)
