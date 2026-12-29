"""Eval harness: load the hand-labelled set, run configurations, report per-field P/R/F1.

Scoring (strict, per field):
  TP: predicted non-null and equal to gold.
  FP: predicted non-null and (gold null OR mismatch).   FN: gold non-null and (pred null OR mismatch).
  A wrong value therefore counts as both an FP and an FN. Precision=TP/(TP+FP), Recall=TP/(TP+FN).
languages are scored per (language, CEFR) item (set-based); a second row scores language names only.
Matching: hours min&max; salary min, max & period; deadline ISO date; location city key; others exact.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Optional

from .pipeline import Extractor
from .util import city_key

EVAL_TODAY = date(2026, 11, 15)
FIELDS = ["role_type", "hours_per_week", "salary", "deadline", "location", "remote_policy",
          "languages (name)", "languages (name+CEFR)"]
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_dataset(data_dir: Path = DATA_DIR) -> list[dict]:
    docs = []
    for p in sorted(Path(data_dir).glob("postings_*.txt")):
        chunks = [c for c in ("\n" + p.read_text(encoding="utf-8")).split("\n### ")[1:]]
        for c in chunks:
            head, _, rest = c.partition("\n")
            gold_line, _, body = rest.partition("\n")
            did, split, tags = [x.strip() for x in head.split("|")]
            docs.append({"id": did, "split": split, "tags": tags.split(","), "lang": did.split("-")[0],
                         "gold": json.loads(gold_line), "text": body.strip("\n")})
    return docs


def gold_value(g: dict, field: str):
    k = {"hours_per_week": "hours"}.get(field, field)
    return g.get(k)


def _eq_pred_gold(field: str, pred, gold) -> bool:
    if field == "hours_per_week":
        return abs(pred.min - gold[0]) < 0.01 and abs(pred.max - gold[1]) < 0.01
    if field == "salary":
        return (abs(pred.min - gold[0]) < 0.5 and abs(pred.max - gold[1]) < 0.5 and pred.period == gold[2])
    if field == "deadline":
        return pred.isoformat() == gold
    if field == "location":
        return city_key(pred) in {city_key(x) for x in gold}
    return pred == gold


class Counts:
    def __init__(self):
        self.tp = self.fp = self.fn = self.support = 0

    def prf(self):
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f


def score(docs: list[dict], preds: list[dict]) -> dict[str, Counts]:
    out = {f: Counts() for f in FIELDS}
    for d, pr in zip(docs, preds):
        g = d["gold"]
        for f in ["role_type", "hours_per_week", "salary", "deadline", "location", "remote_policy"]:
            gv, pv = gold_value(g, f), pr[f]
            c = out[f]
            c.support += gv is not None
            if pv is not None and gv is not None and _eq_pred_gold(f, pv, gv):
                c.tp += 1
            else:
                c.fp += pv is not None
                c.fn += gv is not None
        gl = {(a, b) for a, b in g.get("languages", [])}
        pl = {(x.language, x.cefr) for x in (pr["languages"] or [])}
        for name, gs, ps in (("languages (name+CEFR)", gl, pl),
                             ("languages (name)", {a for a, _ in gl}, {a for a, _ in pl})):
            c = out[name]
            c.support += len(gs)
            c.tp += len(gs & ps)
            c.fp += len(ps - gs)
            c.fn += len(gs - ps)
    return out


def predict(extractor: Extractor, docs: list[dict]) -> list[dict]:
    preds = []
    for d in docs:
        r = extractor.extract(d["text"], today=EVAL_TODAY)
        preds.append({f: getattr(r, f).value for f in
                      ["role_type", "hours_per_week", "salary", "deadline", "location", "remote_policy", "languages"]}
                     | {"_src": {f: getattr(r, f).source for f in ["location"]}})
    return preds


def micro(counts: dict[str, Counts], fields: list[str]) -> tuple[float, float, float]:
    c = Counts()
    for f in fields:
        c.tp += counts[f].tp
        c.fp += counts[f].fp
        c.fn += counts[f].fn
    return c.prf()


def _fmt(counts, name):
    p, r, f = counts.prf()
    return f"| {name} | {counts.support} | {p:.2f} | {r:.2f} | {f:.2f} | {counts.tp}/{counts.fp}/{counts.fn} |"


def render(results: dict[str, dict[str, dict[str, Counts]]], n: dict[str, int]) -> str:
    lines = []
    for split in results:
        lines.append(f"\n#### Split: {split} (n={n[split]} postings)\n")
        cfgs = list(results[split])
        head = "| Field | support | " + " | ".join(f"{c} P / R / F1" for c in cfgs) + " |"
        lines += [head, "|---|---|" + "---|" * len(cfgs)]
        for f in FIELDS + ["micro-avg (6 scalar fields + lang name+CEFR)"]:
            cells = []
            for c in cfgs:
                if f.startswith("micro"):
                    p, r, fs = micro(results[split][c], [x for x in FIELDS if x != "languages (name)"])
                else:
                    p, r, fs = results[split][c][f].prf()
                cells.append(f"{p:.2f} / {r:.2f} / {fs:.2f}")
            sup = (sum(results[split][cfgs[0]][x].support for x in FIELDS if x != "languages (name)")
                   if f.startswith("micro") else results[split][cfgs[0]][f].support)
            lines.append(f"| {f} | {sup} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="jobex-eval", description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(DATA_DIR))
    ap.add_argument("--with-llm", action="store_true", help="also evaluate rules+NER+LLM (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--errors", metavar="SPLIT", help="print per-document errors for a split (dev|heldout|all)")
    ap.add_argument("--out", default=None, help="write markdown + json results to this directory")
    a = ap.parse_args(argv)

    docs = load_dataset(Path(a.data))
    cfgs: dict[str, Extractor] = {"rules": Extractor(use_ner=False, llm=None),
                                  "hybrid (rules+NER)": Extractor(use_ner=True, llm=None)}
    skipped = None
    if a.with_llm:
        if os.environ.get("ANTHROPIC_API_KEY"):
            cfgs["hybrid+LLM"] = Extractor(use_ner=True, llm="auto")
        else:
            skipped = "hybrid+LLM NOT RUN: ANTHROPIC_API_KEY is not set."
    preds = {c: predict(e, docs) for c, e in cfgs.items()}
    splits = {"all": docs, "dev": [d for d in docs if d["split"] == "dev"], "heldout": [d for d in docs if d["split"] == "heldout"]}
    results, n = {}, {}
    for s, sd in splits.items():
        idx = [i for i, d in enumerate(docs) if d in sd]
        results[s] = {c: score(sd, [preds[c][i] for i in idx]) for c in cfgs}
        n[s] = len(sd)
    md = render({k: results[k] for k in ("heldout", "dev", "all")}, n)
    n_lang = {l: sum(d["lang"] == l for d in docs) for l in ("de", "en")}
    header = (f"Eval set: {len(docs)} synthetic postings ({n_lang['de']} de, {n_lang['en']} en); reference date {EVAL_TODAY}. "
              f"NER available: {cfgs['hybrid (rules+NER)'].ner.available}.")
    print(header)
    print(md)
    if skipped:
        print("\n" + skipped)
    if a.errors:
        _print_errors(docs, preds, a.errors)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval_results.md").write_text(header + "\n" + md + ("\n\n" + skipped if skipped else "") + "\n")
        js = {s: {c: {f: {"support": k.support, "tp": k.tp, "fp": k.fp, "fn": k.fn,
                          "precision": round(k.prf()[0], 4), "recall": round(k.prf()[1], 4), "f1": round(k.prf()[2], 4)}
                      for f, k in results[s][c].items()} for c in results[s]} for s in results}
        (out / "eval_results.json").write_text(json.dumps(js, indent=2, ensure_ascii=False))
    return 0


def _print_errors(docs, preds, split):
    print("\n#### Errors (config: hybrid (rules+NER))")
    for d, pr in zip(docs, preds["hybrid (rules+NER)"]):
        if split != "all" and d["split"] != split:
            continue
        for f in ["role_type", "hours_per_week", "salary", "deadline", "location", "remote_policy"]:
            gv, pv = gold_value(d["gold"], f), pr[f]
            ok = (pv is None and gv is None) or (pv is not None and gv is not None and _eq_pred_gold(f, pv, gv))
            if not ok:
                shown = pv.model_dump() if hasattr(pv, "model_dump") else pv
                print(f"{d['id']:6s} {f:15s} gold={gv}  pred={shown}")
        gl = {(a, b) for a, b in d["gold"].get("languages", [])}
        pl = {(x.language, x.cefr) for x in (pr["languages"] or [])}
        if gl != pl:
            print(f"{d['id']:6s} {'languages':15s} gold={sorted(gl, key=str)}  pred={sorted(pl, key=str)}")


if __name__ == "__main__":
    sys.exit(main())
