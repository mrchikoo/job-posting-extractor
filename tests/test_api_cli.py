import json
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from jobex.api import app

client = TestClient(app)
TEXT = "Werkstudent (m/w/d) Backend – München\n20 Std./Woche, 14 € pro Stunde. Deutsch C1. Bewerbungsfrist: 15.12.2026"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and "llm_available" in r.json()


def test_extract():
    r = client.post("/extract", json={"text": TEXT, "today": "2026-11-15", "use_llm": False})
    assert r.status_code == 200
    d = r.json()
    assert d["role_type"]["value"] == "werkstudent" and d["role_type"]["source"] == "rule"
    assert d["hours_per_week"]["value"] == {"min": 20.0, "max": 20.0}
    assert d["deadline"]["value"] == "2026-12-15"
    assert d["languages"]["value"][0]["cefr"] == "C1"
    assert d["remote_policy"]["value"] is None and d["remote_policy"]["confidence"] == 0.0


@pytest.mark.parametrize("payload", [{"text": ""}, {}, {"text": "x" * 70_000}])
def test_extract_validation(payload):
    assert client.post("/extract", json=payload).status_code == 422


def test_demo_served():
    r = client.get("/")
    assert r.status_code == 200 and "jobex" in r.text


def test_cli_json_and_pretty(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text(TEXT, encoding="utf-8")
    out = subprocess.run([sys.executable, "-m", "jobex.cli", "extract", str(f), "--json", "--no-llm", "--today", "2026-11-15"],
                         capture_output=True, text=True, check=True).stdout
    assert json.loads(out)["salary"]["value"]["period"] == "hour"
    pretty = subprocess.run([sys.executable, "-m", "jobex.cli", "extract", str(f), "--no-llm", "--no-ner"],
                            capture_output=True, text=True, check=True).stdout
    assert "werkstudent" in pretty and "20 h/week" in pretty
