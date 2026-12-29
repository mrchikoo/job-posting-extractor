"""`jobex` command line: extract | serve | eval."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from typing import Optional

from . import __version__
from .pipeline import Extractor
from .schema import FIELD_NAMES


def _fmt_value(name: str, f) -> str:
    v = f.value
    if v is None:
        return "—"
    if name == "hours_per_week":
        return f"{v.min:g}" + (f"–{v.max:g}" if v.max != v.min else "") + " h/week"
    if name == "salary":
        amt = f"{v.min:,g}" + (f"–{v.max:,g}" if v.max != v.min else "")
        per = f"/{v.period}" + ("?" if v.period_inferred else "") if v.period else ""
        return f"{amt} EUR{per}"
    if name == "languages":
        return ", ".join(f"{x.language}" + (f" {x.cefr}" if x.cefr else f" ({x.level_text})" if x.level_text else "")
                         + (" [preferred]" if x.requirement == "preferred" else "") for x in v)
    return str(v)


def render_pretty(res) -> str:
    rows = []
    for n in FIELD_NAMES:
        f = getattr(res, n)
        ev = "; ".join(repr(e.text[:50]) for e in f.evidence[:3])
        rows.append((n, _fmt_value(n, f), f"{f.confidence:.2f}", f.source or "—", ev))
    w = [max(len(r[i]) for r in rows + [("field", "value", "conf", "source", "evidence")]) for i in range(4)]
    out = [f"{'field':<{w[0]}}  {'value':<{w[1]}}  {'conf':<{w[2]}}  {'source':<{w[3]}}  evidence"]
    out += [f"{r[0]:<{w[0]}}  {r[1]:<{w[1]}}  {r[2]:<{w[2]}}  {r[3]:<{w[3]}}  {r[4]}" for r in rows]
    m = res.meta
    out.append(f"\npipeline: {m.pipeline} | llm_available: {m.llm_available} | llm_used: {m.llm_used}")
    out += [f"warning: {w_}" for w_ in m.warnings]
    return "\n".join(out)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="jobex", description="Extract structured fields from job postings (DE/EN).")
    ap.add_argument("--version", action="version", version=f"jobex {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("extract", help="extract fields from a text file ('-' = stdin)")
    ex.add_argument("file")
    ex.add_argument("--json", action="store_true", help="print JSON instead of a table")
    ex.add_argument("--no-ner", action="store_true", help="rules only (skip spaCy)")
    ex.add_argument("--no-llm", action="store_true", help="never call an LLM, even if ANTHROPIC_API_KEY is set")
    ex.add_argument("--today", type=date.fromisoformat, help="reference date for deadlines without a year (YYYY-MM-DD)")

    sv = sub.add_parser("serve", help="run the FastAPI service + demo page")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)

    sub.add_parser("eval", help="run the evaluation (forwards extra args to jobex.evaluation)", add_help=False)

    args, rest = ap.parse_known_args(argv)
    if args.cmd == "eval":
        from .evaluation import main as eval_main
        return eval_main(rest)
    if rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("jobex.api:app", host=args.host, port=args.port)
        return 0
    text = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    ext = Extractor(use_ner=not args.no_ner, llm=None if args.no_llm else "auto", today=args.today)
    res = ext.extract(text)
    print(res.model_dump_json(indent=2) if args.json else render_pretty(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
