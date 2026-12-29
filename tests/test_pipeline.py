import json
from datetime import date

from jobex.llm import AnthropicProvider, NullProvider
from jobex.pipeline import Extractor, _coerce
from jobex.schema import ExtractionResult

TODAY = date(2026, 11, 15)
POSTING = "Allrounder (m/w/d)\nBäckerei Sonnenschein sucht Hilfe, 2.000 € brutto im Monat, melde dich bis 20.12.2026."


class FakeLLM:
    name = "fake"
    available = True

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def extract(self, text, fields):
        self.calls.append(list(fields))
        return {k: v for k, v in self.answers.items() if k in fields}


def test_no_llm_returns_null_with_zero_confidence():
    r = Extractor(use_ner=False, llm=None).extract("Allrounder (m/w/d) gesucht.", today=TODAY)
    assert r.location.value is None and r.location.confidence == 0.0 and r.location.source is None
    assert r.meta.llm_used is False


def test_auto_without_key_degrades_gracefully(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = Extractor(use_ner=False, llm="auto").extract("Allrounder (m/w/d) gesucht.", today=TODAY)
    assert r.meta.llm_available is False and r.role_type.value is None
    assert any("no provider" in w for w in r.meta.warnings)


def test_llm_only_called_for_missing_fields_and_evidence_verified():
    llm = FakeLLM({"location": {"value": "Lüneburg", "evidence": "Bäckerei Sonnenschein", "confidence": 0.9}})
    r = Extractor(use_ner=False, llm=llm).extract(POSTING, today=TODAY)
    assert len(llm.calls) == 1
    assert "salary" not in llm.calls[0] and "deadline" not in llm.calls[0]   # rules already filled these
    assert "location" in llm.calls[0]
    assert r.location.value == "Lüneburg" and r.location.source == "llm"
    assert r.location.evidence[0].text == "Bäckerei Sonnenschein"
    assert r.salary.source == "rule"                                         # rule values are not overwritten


def test_llm_answer_with_unverifiable_evidence_is_discounted():
    llm = FakeLLM({"location": {"value": "Lüneburg", "evidence": "this quote is not in the text", "confidence": 0.9}})
    r = Extractor(use_ner=False, llm=llm).extract(POSTING, today=TODAY)
    assert r.location.value == "Lüneburg" and r.location.confidence <= 0.45 and r.location.evidence == []


def test_llm_garbage_is_ignored():
    llm = FakeLLM({"role_type": {"value": "astronaut", "evidence": "x"},
                   "hours_per_week": {"value": {"min": 90, "max": 100}, "evidence": "x"},
                   "deadline": {"value": "not-a-date"}, "remote_policy": "hybrid"})
    r = Extractor(use_ner=False, llm=llm).extract("Allrounder (m/w/d)", today=TODAY)
    assert r.role_type.value is None and r.hours_per_week.value is None and r.deadline.value is None


def test_low_confidence_rule_result_is_sent_to_llm():
    # "Voll- oder Teilzeit" is ambiguous -> rule confidence 0.6; threshold 0.7 sends it to the LLM
    llm = FakeLLM({"role_type": {"value": "teilzeit", "evidence": "Teilzeit", "confidence": 0.95}})
    r = Extractor(use_ner=False, llm=llm, llm_threshold=0.7).extract("Pflegekraft in Voll- oder Teilzeit", today=TODAY)
    assert "role_type" in llm.calls[0] and r.role_type.value == "teilzeit" and r.role_type.source == "llm"


class _Resp:
    def __init__(self, text):
        self.content = [type("B", (), {"text": text})()]


class _FakeClient:
    def __init__(self, text=None, boom=False):
        self.text, self.boom, self.kw = text, boom, None
        self.messages = self

    def create(self, **kw):
        self.kw = kw
        if self.boom:
            raise RuntimeError("network down")
        return _Resp(self.text)


def test_anthropic_provider_parses_json_and_survives_errors():
    ok = AnthropicProvider(client=_FakeClient('Here: {"location": {"value": "Kiel", "evidence": "Kiel", "confidence": 0.8}}'))
    assert ok.extract("Kiel", ["location"])["location"]["value"] == "Kiel"
    assert ok.client.kw["system"] and "claude" in ok.model
    bad = AnthropicProvider(client=_FakeClient(boom=True))
    assert bad.extract("x", ["location"]) == {} and "network down" in bad.last_error
    r = Extractor(use_ner=False, llm=bad).extract("Allrounder (m/w/d)", today=TODAY)
    assert any("LLM call failed" in w for w in r.meta.warnings)


def test_null_provider():
    assert NullProvider().available is False and NullProvider().extract("x", ["location"]) == {}


def test_coerce_languages():
    res = _coerce("languages", {"value": [{"language": "german", "cefr": "C1"}, {"language": "French", "cefr": "Z9"}],
                                 "evidence": "Deutsch C1", "confidence": 0.8}, "Wir erwarten Deutsch C1.")
    assert [(l.language, l.cefr) for l in res.value] == [("German", "C1"), ("French", None)]


def test_hybrid_uses_ner_for_free_text_location(hybrid):
    r = hybrid.extract("Praktikum Marketing (m/w/d) in Hamburg\n3 Monate in Vollzeit.", today=TODAY)
    assert r.location.value == "Hamburg" and r.location.source == "ner"


def test_result_schema_roundtrip(hybrid):
    r = hybrid.extract("Werkstudent (m/w/d) – München\n20 Std./Woche, 14 € pro Stunde", today=TODAY)
    again = ExtractionResult.model_validate(json.loads(r.model_dump_json()))
    assert again.hours_per_week.value.max == 20 and again.salary.value.period == "hour"
