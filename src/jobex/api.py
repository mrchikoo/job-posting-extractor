"""FastAPI service: POST /extract, GET /health, and the static demo page at /."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from . import __version__
from .ner import NerLocation
from .pipeline import Extractor
from .schema import ExtractionResult, ExtractRequest

app = FastAPI(title="jobex", version=__version__,
              description="Hybrid rules + NER + optional-LLM extraction of job-posting fields (DE/EN).")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("JOBEX_CORS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])

DEMO = next((p for p in (Path(os.environ.get("JOBEX_DEMO", "")), Path(__file__).resolve().parents[2] / "demo" / "index.html",
                         Path("/app/demo/index.html")) if p.is_file()), None)


@lru_cache(maxsize=1)
def _ner() -> NerLocation:
    return NerLocation()


@lru_cache(maxsize=2)
def _extractor(use_ner: bool, use_llm: bool) -> Extractor:
    return Extractor(use_ner=use_ner, llm="auto" if use_llm else None, ner=_ner() if use_ner else None)


@app.get("/health")
def health() -> dict:
    ner = _ner()
    llm = _extractor(True, True).llm
    return {"status": "ok", "version": __version__, "ner_available": ner.available, "llm_available": bool(llm.available)}


@app.post("/extract", response_model=ExtractionResult)
def extract(req: ExtractRequest) -> ExtractionResult:
    # NOTE: if an LLM provider is configured, the posting text is sent to that provider for ambiguous fields.
    return _extractor(req.use_ner, req.use_llm).extract(req.text, today=req.today)


if DEMO:
    @app.get("/", include_in_schema=False)
    def demo() -> FileResponse:
        return FileResponse(DEMO)
