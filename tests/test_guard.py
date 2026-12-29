import pytest
from fastapi.testclient import TestClient

from jobex import api
from jobex.guard import DailyBudget, SlidingWindow, client_ip

TEXT = "Werkstudent (m/w/d) Backend – München\n20 Std./Woche. Deutsch C1."


@pytest.fixture(autouse=True)
def fresh_limits():
    api._rate, api._llm_ip, api._llm_day = SlidingWindow(), SlidingWindow(), DailyBudget()
    yield


def test_sliding_window():
    w = SlidingWindow()
    assert [w.allow("a", 2, 60, now=t) for t in (0, 1, 2)] == [True, True, False]
    assert w.allow("b", 2, 60, now=2) and w.allow("a", 2, 60, now=61)  # other key / window passed
    assert w.allow("a", 0, 60)  # limit 0 = off


def test_daily_budget():
    b = DailyBudget()
    assert [b.take(2) for _ in range(3)] == [True, True, False]


def test_client_ip_uses_last_forwarded_entry_only_when_trusted():
    h = {"x-forwarded-for": "6.6.6.6, 1.2.3.4"}
    assert client_ip(h, "10.0.0.1", True) == "1.2.3.4"  # spoofed first hop ignored
    assert client_ip(h, "10.0.0.1", False) == "10.0.0.1"


def test_rate_limit_429(monkeypatch):
    monkeypatch.setattr(api.LIMITS, "rate_per_min", 3)
    c = TestClient(api.app)
    codes = [c.post("/extract", json={"text": TEXT, "use_llm": False}).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    assert c.get("/health").status_code == 200  # GETs are not limited


def test_text_and_body_limits(monkeypatch):
    monkeypatch.setattr(api.LIMITS, "max_chars", 100)
    c = TestClient(api.app)
    assert c.post("/extract", json={"text": "x" * 101, "use_llm": False}).status_code == 413
    assert c.post("/extract", json={"text": "x" * 20_000}).status_code == 413  # body-size guard
    assert c.post("/extract", json={"text": TEXT[:90], "use_llm": False}).status_code == 200


def test_llm_never_called_without_server_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    api._extractor.cache_clear()
    d = TestClient(api.app).post("/extract", json={"text": TEXT, "use_llm": True}).json()
    assert d["meta"]["llm_used"] is False and d["meta"]["llm_available"] is False


class _Fake:
    available = True
    calls = 0

    def complete(self, *a, **k):  # pragma: no cover - must never be reached once capped
        _Fake.calls += 1
        return "{}"


def test_llm_caps_degrade_gracefully(monkeypatch):
    seen = []

    class FakeExtractor:
        llm = _Fake()

        def extract(self, text, today=None):
            from jobex.pipeline import Extractor
            r = Extractor(use_ner=False, llm=None).extract(text, today=today)
            return r

    def fake_extractor(use_ner, use_llm):
        seen.append(use_llm)
        return FakeExtractor()

    monkeypatch.setattr(api, "_extractor", fake_extractor)
    monkeypatch.setattr(api.LIMITS, "llm_per_ip_hour", 2)
    c = TestClient(api.app)
    warns = [c.post("/extract", json={"text": TEXT}).json()["meta"]["warnings"] for _ in range(3)]
    assert warns[0] == [] and warns[1] == [] and "hourly limit" in warns[2][0]
    monkeypatch.setattr(api.LIMITS, "llm_enabled", False)
    assert "disabled" in c.post("/extract", json={"text": TEXT}).json()["meta"]["warnings"][0]
