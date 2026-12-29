"""FastAPI service: POST /extract, GET /health, and the static demo page at /."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from . import __version__
from .guard import DailyBudget, Limits, SlidingWindow, client_ip
from .ner import NerLocation
from .pipeline import Extractor
from .schema import ExtractionResult, ExtractRequest

app = FastAPI(title="jobex", version=__version__,
              description="Hybrid rules + NER + optional-LLM extraction of job-posting fields (DE/EN).")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("JOBEX_CORS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])

DEMO = next((p for p in (Path(os.environ.get("JOBEX_DEMO", "")), Path(__file__).resolve().parents[2] / "demo" / "index.html",
                         Path("/app/demo/index.html")) if p.is_file()), None)


LIMITS = Limits()
_rate, _llm_ip, _llm_day = SlidingWindow(), SlidingWindow(), DailyBudget()


@app.middleware("http")
async def _guard(request: Request, call_next):
    if request.method == "POST":
        ip = client_ip(request.headers, request.client.host if request.client else None, LIMITS.trust_proxy)
        if not _rate.allow(ip, LIMITS.rate_per_min, 60):
            return JSONResponse({"detail": "Rate limit exceeded; try again in a minute."}, status_code=429,
                                headers={"Retry-After": "60"})
        cl = request.headers.get("content-length")
        if cl is None:
            return JSONResponse({"detail": "Content-Length required."}, status_code=411)
        if not cl.isdigit() or int(cl) > LIMITS.max_body_bytes:
            return JSONResponse({"detail": f"Request body too large (limit {LIMITS.max_body_bytes} bytes)."}, status_code=413)
        request.state.ip = ip
    return await call_next(request)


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
def extract(req: ExtractRequest, request: Request) -> ExtractionResult:
    if len(req.text) > LIMITS.max_chars:
        raise HTTPException(413, f"Text too long ({len(req.text)} chars; limit {LIMITS.max_chars}).")
    # The LLM (which costs the server owner money) is used only if: a key is set server-side, it is not switched
    # off, the client asked for it, and both the per-IP and the global daily budget still have room.
    use_llm, note = req.use_llm, None
    if use_llm and _extractor(req.use_ner, True).llm.available:
        ip = getattr(request.state, "ip", "unknown")
        if not LIMITS.llm_enabled:
            use_llm, note = False, "LLM fallback is disabled on this server."
        elif not _llm_ip.allow(ip, LIMITS.llm_per_ip_hour, 3600):
            use_llm, note = False, "LLM fallback skipped: per-user hourly limit reached."
        elif not _llm_day.take(LIMITS.llm_daily_cap):
            use_llm, note = False, "LLM fallback skipped: server daily budget reached."
    res = _extractor(req.use_ner, use_llm).extract(req.text, today=req.today)
    if note:
        res.meta.warnings.append(note)
    return res


if DEMO:
    @app.get("/", include_in_schema=False)
    def demo() -> FileResponse:
        return FileResponse(DEMO)
