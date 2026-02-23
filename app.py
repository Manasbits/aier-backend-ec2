"""
app.py — HTTP API for AIER (EC2 / production).

Repo root = this directory. Run with:
    uvicorn app:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /                  — Health check (for ALB/EC2)
    GET  /health            — Health check
    POST /analyze           — Run analysis, returns HTML report
    GET  /modes             — List valid analysis modes
    GET  /reports           — List saved HTML reports (JSON)
    GET  /reports/{filename} — Serve a saved HTML report
    GET  /tickers           — List valid ticker symbols
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import firebase_admin
from firebase_admin import credentials, firestore, storage
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from main import VALID_MODES, load_agent
from utils.axiom_logging import get_logger, setup_logging

setup_logging()

_agents_dir = _ROOT / "agents"
_ALLOWED_AGENTS = sorted(
    p.stem for p in _agents_dir.glob("agent*.py")
    if p.stem != "__init__"
)
ALLOWED_AGENTS = _ALLOWED_AGENTS if _ALLOWED_AGENTS else ["agent"]

_OUTPUT_DIR = _ROOT / "output"
_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Firebase init
# ---------------------------------------------------------------------------

_firebase_cred_path = os.getenv("FIREBASE_SERVICE_ACCOUNT_KEY", "").strip()

if _firebase_cred_path and not firebase_admin._apps:
    if _firebase_cred_path.startswith("{"):
        cred = credentials.Certificate(json.loads(_firebase_cred_path))
    else:
        cred = credentials.Certificate(_firebase_cred_path)
    firebase_admin.initialize_app(cred, {
        "storageBucket": os.getenv("FIREBASE_STORAGE_BUCKET", ""),
    })

_firestore_db = firestore.client() if firebase_admin._apps else None
_storage_bucket = storage.bucket() if firebase_admin._apps else None

# ---------------------------------------------------------------------------
# Request-ID middleware
# ---------------------------------------------------------------------------

class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="AIER API",
    description="AI Investment Research Engine — run analysis and get HTML reports.",
    version="1.0.0",
)
app.add_middleware(RequestIDMiddleware)

_frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[_frontend_origin, "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Report-File"],
)


# ---------------------------------------------------------------------------
# Request/response models
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    ticker: str = Field(..., min_length=1, description="Stock ticker, e.g. ANGELONE, RELIANCE")
    mode: str = Field(default="full_report", description="Analysis mode")
    agent: str = Field(default="agent", description="Agent module name (default: agent)")
    userId: Optional[str] = Field(default=None, description="Firebase Auth UID")
    requestId: Optional[str] = Field(default=None, description="Frontend-generated request UUID")


# ---------------------------------------------------------------------------
# Firestore helpers
# ---------------------------------------------------------------------------

def _update_firestore_status(request_id: str, status: str, extra: dict | None = None):
    if not _firestore_db:
        return
    doc_ref = _firestore_db.collection("requests").document(request_id)
    data = {"status": status, "updatedAt": firestore.SERVER_TIMESTAMP}
    if extra:
        data.update(extra)
    doc_ref.set(data, merge=True)


def _upload_to_storage(html: str, request_id: str, filename: str) -> str | None:
    if not _storage_bucket:
        return None
    blob = _storage_bucket.blob(f"reports/{request_id}.html")
    blob.upload_from_string(html, content_type="text/html")
    blob.make_public()
    return blob.public_url


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=PlainTextResponse)
@app.get("/health", response_class=PlainTextResponse)
def health():
    """Health check for load balancers and monitoring."""
    return "OK"


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(body: AnalyzeRequest, request: Request):
    """Run analysis for the given ticker and mode. Returns the HTML report."""
    request_id = body.requestId or getattr(request.state, "request_id", str(uuid.uuid4()))
    ticker = body.ticker.strip().upper()
    log = get_logger("api", request_id=request_id, ticker=ticker, mode=body.mode, agent=body.agent)
    start = time.time()

    if not ticker:
        raise HTTPException(status_code=400, detail="ticker is required")
    if body.mode not in VALID_MODES:
        raise HTTPException(status_code=400, detail=f"mode must be one of: {', '.join(VALID_MODES)}")
    if body.agent not in ALLOWED_AGENTS:
        raise HTTPException(status_code=400, detail=f"agent must be one of: {', '.join(ALLOWED_AGENTS)}")

    _update_firestore_status(request_id, "processing", {
        "userId": body.userId or "",
        "ticker": ticker,
        "mode": body.mode,
        "createdAt": firestore.SERVER_TIMESTAMP if _firestore_db else datetime.now().isoformat(),
    })

    log.info("Analysis started", extra={"event": "request_start", "phase": "init"})

    run_analysis = load_agent(body.agent)

    try:
        html = await run_analysis(ticker, body.mode, request_id=request_id)
    except ValueError as e:
        duration = time.time() - start
        log.warning("Analysis failed (ValueError): %s", e,
                     extra={"event": "request_fail", "phase": "error", "duration_s": round(duration, 1)})
        _update_firestore_status(request_id, "failed", {"errorDetail": str(e)})
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        duration = time.time() - start
        log.error("Analysis failed: %s", e, exc_info=True,
                   extra={"event": "request_fail", "phase": "error", "duration_s": round(duration, 1)})
        _update_firestore_status(request_id, "failed", {"errorDetail": str(e)})
        raise HTTPException(status_code=500, detail=str(e))

    duration = time.time() - start
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_id = request_id[:8]
    report_filename = f"{ticker}_{body.mode}_{timestamp}_{short_id}.html"
    report_path = _OUTPUT_DIR / report_filename

    try:
        report_path.write_text(html, encoding="utf-8")
    except OSError as e:
        log.warning("Failed to save report to disk: %s", e)

    report_url = _upload_to_storage(html, request_id, report_filename)

    _update_firestore_status(request_id, "completed", {
        "reportUrl": report_url or "",
        "reportFilename": report_filename,
        "completedAt": firestore.SERVER_TIMESTAMP if _firestore_db else datetime.now().isoformat(),
    })

    log.info("Analysis complete",
             extra={"event": "request_done", "phase": "done",
                    "duration_s": round(duration, 1),
                    "report_file": report_filename,
                    "status_code": 200})

    response = HTMLResponse(content=html)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Report-File"] = report_filename
    return response


@app.get("/modes", response_class=PlainTextResponse)
def modes():
    """List valid analysis modes."""
    return "\n".join(VALID_MODES)


# ---------------------------------------------------------------------------
# Tickers
# ---------------------------------------------------------------------------

@app.get("/tickers")
async def list_tickers():
    """Return all valid ticker symbols from the database."""
    from utils.db import get_pool
    try:
        pool = await get_pool()
        rows = await pool.fetch("SELECT ticker FROM companies ORDER BY ticker")
        tickers = [r["ticker"] for r in rows]
        return JSONResponse(content=tickers)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch tickers: {e}")


# ---------------------------------------------------------------------------
# Reports browsing
# ---------------------------------------------------------------------------

_SAFE_FILENAME = re.compile(r"^[A-Za-z0-9_\-]+\.html$")


@app.get("/reports")
def list_reports():
    """List all saved HTML reports, newest first."""
    files = sorted(_OUTPUT_DIR.glob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True)
    items = []
    for f in files:
        parts = f.stem.split("_")
        items.append({
            "filename": f.name,
            "ticker": parts[0] if parts else "",
            "mode": parts[1] if len(parts) > 1 else "",
            "size_bytes": f.stat().st_size,
            "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
        })
    return JSONResponse(content=items)


@app.get("/reports/{filename}")
def get_report(filename: str):
    """Serve a saved HTML report by filename."""
    if not _SAFE_FILENAME.match(filename):
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = _OUTPUT_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(path, media_type="text/html", filename=filename)
