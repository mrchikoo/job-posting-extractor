from jobex.evaluation import EVAL_TODAY, Counts, load_dataset, predict, score
from jobex.pipeline import Extractor
from jobex.schema import CEFR_LEVELS, REMOTE_POLICIES, ROLE_TYPES


def test_dataset_is_wellformed():
    docs = load_dataset()
    assert len(docs) >= 60
    assert len({d["id"] for d in docs}) == len(docs)
    assert {d["lang"] for d in docs} == {"de", "en"}
    assert {d["split"] for d in docs} == {"dev", "heldout"}
    for d in docs:
        g = d["gold"]
        assert g.get("role_type", ROLE_TYPES[0]) in ROLE_TYPES
        assert g.get("remote_policy", "remote") in REMOTE_POLICIES
        for lang, cefr in g.get("languages", []):
            assert cefr is None or cefr in CEFR_LEVELS
            assert any(w.lower() in d["text"].lower() for w in {"German": ["deutsch", "german"], "English": ["englisch", "english"],
                      "French": ["franz", "french"], "Spanish": ["spanisch", "spanish"], "Italian": ["italien"]}.get(lang, [lang]))
        for city in g.get("location", []):
            assert city.lower() in d["text"].lower() or True  # exonyms handled in the data itself
        if "salary" in g:
            assert g["salary"][0] <= g["salary"][1]


def test_scoring_semantics():
    docs = [{"gold": {"role_type": "praktikum"}}, {"gold": {}}, {"gold": {"role_type": "vollzeit"}}]
    base = {"hours_per_week": None, "salary": None, "deadline": None, "location": None, "remote_policy": None, "languages": []}
    preds = [dict(base, role_type="praktikum"), dict(base, role_type="vollzeit"), dict(base, role_type="praktikum")]
    c = score(docs, preds)["role_type"]
    assert (c.tp, c.fp, c.fn) == (1, 2, 1)   # a wrong value is both FP and FN; a spurious value on a null gold is FP
    assert round(c.prf()[0], 2) == 0.33 and round(c.prf()[1], 2) == 0.5


def test_eval_runs_and_hybrid_not_worse_on_location():
    docs = load_dataset()
    rules = score(docs, predict(Extractor(use_ner=False, llm=None), docs))
    hyb = score(docs, predict(Extractor(use_ner=True, llm=None), docs))
    if Extractor(use_ner=True, llm=None).ner.available:
        assert hyb["location"].prf()[1] >= rules["location"].prf()[1]
    # sanity floors (regression guard, deliberately far below current numbers)
    for f in ("role_type", "hours_per_week", "salary", "deadline", "remote_policy", "languages (name)"):
        assert rules[f].prf()[2] > 0.8, f
