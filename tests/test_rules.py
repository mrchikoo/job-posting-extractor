from datetime import date

import pytest

from jobex import rules
from jobex.util import clean_text

TODAY = date(2026, 11, 15)


def v(f):
    return f.value


@pytest.mark.parametrize("text,lo,hi", [
    ("20 Std./Woche", 20, 20), ("bis zu 20 Stunden pro Woche", 20, 20), ("12 bis 16 Wochenstunden", 12, 16),
    ("up to 20 hours per week", 20, 20), ("25 hrs/wk", 25, 25), ("38,5-Stunden-Woche", 38.5, 38.5),
    ("Wochenarbeitszeit: 38 Stunden", 38, 38), ("Vollzeit (40 Std.)", 40, 40), ("24 hours a week", 24, 24),
    ("15–20 h/Woche", 15, 20),
])
def test_hours_positive(text, lo, hi):
    h = v(rules.extract_hours(clean_text(text)))
    assert (h.min, h.max) == (lo, hi)


@pytest.mark.parametrize("text", ["8 Stunden pro Tag", "13,50 € pro Stunde", "30 Tage Urlaub", "Team von 40 Personen"])
def test_hours_negative(text):
    assert rules.extract_hours(text).value is None


@pytest.mark.parametrize("text,lo,hi,per", [
    ("Vergütung: 12,50 €/Std.", 12.5, 12.5, "hour"),
    ("Gehalt: 55.000 – 65.000 € brutto p.a.", 55000, 65000, "year"),
    ("Gehalt 2.800–3.200 € brutto/Monat", 2800, 3200, "month"),
    ("Salary: €45,000–55,000 per year", 45000, 55000, "year"),
    ("Pay: €16–18 per hour", 16, 18, "hour"),
    ("Tagessatz 450–550 €", 450, 550, "day"),
    ("Gehalt: €70k–90k per year", 70000, 90000, "year"),
    ("Vergütung: 1. Jahr 1.050 €, 2. Jahr 1.150 €, 3. Jahr 1.250 € im Monat", 1050, 1250, "month"),
])
def test_salary(text, lo, hi, per):
    s = v(rules.extract_salary(clean_text(text)))
    assert (s.min, s.max, s.period) == (lo, hi, per)


def test_salary_ignores_funding_and_unlabelled_amounts():
    assert rules.extract_salary("We raised a €25M Series B. Finanzierungsrunde über 30 Mio. €.").value is None
    assert rules.extract_salary("Gutschein im Wert von 30 € zum Geburtstag").value is None


def test_salary_inferred_period_is_flagged():
    r = rules.extract_salary("Gehalt: ca. 2.350 € brutto")
    assert r.value.period == "month" and r.value.period_inferred and r.confidence < 0.7


@pytest.mark.parametrize("text,iso", [
    ("Bewerbungsfrist: 15.12.2026", "2026-12-15"),
    ("Bewerbungsfrist: 15.12.", "2026-12-15"),
    ("Bewerbungen bitte bis 15. Januar.", "2027-01-15"),          # no year -> next occurrence
    ("Application deadline: January 15, 2027", "2027-01-15"),
    ("Apply by 10 January 2027.", "2027-01-10"),
    ("Closing date: 01/12/2026", "2026-12-01"),
    ("Deadline: 2026-12-20", "2026-12-20"),
])
def test_deadline(text, iso):
    assert rules.extract_deadline(clean_text(text), TODAY).value.isoformat() == iso


@pytest.mark.parametrize("text", [
    "Die Stelle ist befristet bis zum 31.03.2027.", "Startdatum ab 01.02.2027", "The internship runs until 30 June 2027.",
    "Bewerbungen werden laufend geprüft.",
])
def test_deadline_ignores_start_and_contract_end(text):
    assert rules.extract_deadline(text, TODAY).value is None


def test_deadline_picks_application_date_among_several():
    t = "Befristet bis zum 31.03.2027. Bewerbungen richte bitte bis zum 20.11. an uns."
    assert rules.extract_deadline(t, TODAY).value.isoformat() == "2026-11-20"


def langs(text):
    r = rules.extract_languages(clean_text(text)).value or []
    return {(x.language, x.cefr) for x in r}


def test_languages_cefr_attachment():
    assert langs("Deutsch (C1), Englisch (B2)") == {("German", "C1"), ("English", "B2")}
    assert langs("Deutsch und Englisch jeweils mindestens B2") == {("German", "B2"), ("English", "B2")}
    assert langs("Sehr gute Deutschkenntnisse (mind. C1)") == {("German", "C1")}
    assert langs("B2 in Deutsch") == {("German", "B2")}
    assert langs("German at C1 level, English B2") == {("German", "C1"), ("English", "B2")}


def test_languages_without_cefr_and_hyphen_compounds():
    assert langs("Sehr gute Deutsch- und Englischkenntnisse") == {("German", None), ("English", None)}
    r = rules.extract_languages("Du sprichst fließend Englisch.")
    assert r.value[0].level_text == "fluent"


def test_languages_traps():
    assert langs("German Aerospace Analytics is hiring a data engineer.") == set()
    assert langs("Die Deutsche Handelsbank AG sucht Verstärkung in Deutschland.") == set()
    assert langs("Deutschkenntnisse sind nicht erforderlich. Englisch C1 ist zwingend.") == {("English", "C1")}
    assert langs("Englisch C1 ist Voraussetzung, Deutsch nicht erforderlich") == {("English", "C1")}
    assert langs("Fluent English is required, German is not needed.") == {("English", None)}
    assert langs("No German required. English (C1).") == {("English", "C1")}
    assert langs("B2B sales experience") == set()


def test_languages_preferred_flag():
    r = rules.extract_languages("Englisch C1 wird vorausgesetzt, Spanisch ist von Vorteil.")
    by = {x.language: x.requirement for x in r.value}
    assert by == {"English": "required", "Spanish": "preferred"}


@pytest.mark.parametrize("text,expected", [
    ("Werkstudent (m/w/d) Softwareentwicklung – München", "werkstudent"),
    ("Praktikum Marketing (m/w/d)", "praktikum"),
    ("Software Engineering Intern (m/f/d)", "praktikum"),
    ("Ausbildung zum Fachinformatiker (m/w/d)", "ausbildung"),
    ("Duales Studium BWL", "dual_studium"),
    ("Master-/Bachelorarbeit im Bereich NLP", "abschlussarbeit"),
    ("Bachelor's Thesis in Computer Vision", "abschlussarbeit"),
    ("Aushilfe (Minijob) Kaffeebar", "minijob"),
    ("Technical Writer (Freiberufler, m/w/d)", "freelance"),
    ("Trainee-Programm Finance", "trainee"),
    ("Büroassistenz (m/w/d) in Teilzeit", "teilzeit"),
    ("Praktikant oder Werkstudent (m/w/d)", "praktikum"),
    ("Pflegefachkraft in Voll- oder Teilzeit", "vollzeit"),
])
def test_role_type_title(text, expected):
    assert rules.extract_role_type(text).value == expected


def test_role_type_body_and_experience_trap():
    t = "Junior Account Manager (m/w/d)\nDu hast erste Praxiserfahrung, z. B. durch Praktika oder als Werkstudent, und willst Vollzeit durchstarten?"
    r = rules.extract_role_type(t)
    assert r.value == "vollzeit"
    t2 = "Bürokaufmann (m/w/d) in Vollzeit\nDu hast eine abgeschlossene Ausbildung als Bürokaufmann."
    assert rules.extract_role_type(t2).value == "vollzeit"
    assert rules.extract_role_type("Backend Engineer\nSpannende Aufgaben warten.").value is None


@pytest.mark.parametrize("text,expected", [
    ("Du arbeitest zu 100 % remote.", "remote"), ("Remote-first Unternehmen", "remote"), ("fully remote", "remote"),
    ("Hybrid, 2 Tage im Büro", "hybrid"), ("2 Tage Homeoffice pro Woche", "hybrid"), ("mobiles Arbeiten möglich", "hybrid"),
    ("Homeoffice ist leider nicht möglich.", "onsite"), ("Remote work is not possible", "onsite"),
    ("Präsenzstelle am Standort Berlin", "onsite"), ("On site only.", "onsite"),
])
def test_remote(text, expected):
    assert rules.extract_remote(text).value == expected


def test_remote_nothing():
    assert rules.extract_remote("Wir suchen Verstärkung.").value is None


@pytest.mark.parametrize("text,city", [
    ("Standort: Berlin (Büro in Kreuzberg)", "Berlin"),
    ("Werkstudent (m/w/d) Softwareentwicklung – München", "München"),
    ("Aushilfe (Minijob) Kaffeebar – Köln-Ehrenfeld", "Köln"),
    ("Part-Time Receptionist (m/f/d), Munich", "München"),
    ("Backend Engineer\nWir haben unser Büro in Hannover.", "Hannover"),
])
def test_location_rules(text, city):
    assert rules.extract_location(text).value == city


def test_location_stoplist():
    assert rules.extract_location("Copy Editor (English)").value is None
    assert rules.extract_location("Graduate Programme – Finance").value is None


def test_evidence_offsets_index_original_text():
    raw = "Titel\r\nWerkstudent 20 Std./Woche\u00a0bei 15 € pro Stunde"
    from jobex.pipeline import Extractor
    res = Extractor(use_ner=False, llm=None).extract(raw, today=TODAY)
    for f in (res.role_type, res.hours_per_week, res.salary):
        for e in f.evidence:
            assert raw[e.start:e.end] == e.text or clean_text(raw)[e.start:e.end] == e.text
            assert e.end - e.start == len(e.text)
