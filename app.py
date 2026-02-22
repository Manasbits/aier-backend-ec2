"""
app.py — HTTP API for AIER (EC2 / production).

Repo root = this directory. Run with:
    uvicorn app:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /         — Health check (for ALB/EC2)
    GET  /health   — Health check
    POST /analyze  — Body: {"ticker": "ANGELONE", "mode": "full_report", "agent": "agent"}
                    Returns: HTML report (Content-Type: text/html)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Repo root = directory containing app.py
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from main import VALID_MODES, load_agent

# Agent modules: agents/agent*.py
_agents_dir = _ROOT / "agents"
_ALLOWED_AGENTS = sorted(
    p.stem for p in _agents_dir.glob("agent*.py")
    if p.stem != "__init__"
)
ALLOWED_AGENTS = _ALLOWED_AGENTS if _ALLOWED_AGENTS else ["agent"]

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="AIER API",
    description="AI Investment Research Engine — run analysis and get HTML reports.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Request/response models
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    ticker: str = Field(..., min_length=1, description="Stock ticker, e.g. ANGELONE, RELIANCE")
    mode: str = Field(
        default="full_report",
        description="Analysis mode",
    )
    agent: str = Field(default="agent", description="Agent module name (default: agent)")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=PlainTextResponse)
@app.get("/health", response_class=PlainTextResponse)
def health():
    """Health check for load balancers and monitoring."""
    return "OK"


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(body: AnalyzeRequest):
    """
    Run analysis for the given ticker and mode. Returns the HTML report.
    """
    ticker = body.ticker.strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="ticker is required")
    if body.mode not in VALID_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"mode must be one of: {', '.join(VALID_MODES)}",
        )
    if body.agent not in ALLOWED_AGENTS:
        raise HTTPException(
            status_code=400,
            detail=f"agent must be one of: {', '.join(ALLOWED_AGENTS)}",
        )

    run_analysis = load_agent(body.agent)

    try:
        html = await run_analysis(ticker, body.mode)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return HTMLResponse(content=html)


@app.get("/modes", response_class=PlainTextResponse)
def modes():
    """List valid analysis modes."""
    return "\n".join(VALID_MODES)
