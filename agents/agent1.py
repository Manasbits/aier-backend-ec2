"""
agent1.py — Three-loop architecture: Plan → Execute → Compile

All three loops use Claude Sonnet 4.6 with extended thinking enabled.
The execution loop is a single agent that calls tools — including a
`read_document` tool that internally invokes Gemini 2.5 Flash-Lite to
handle large annual reports and earnings call transcripts.

Loops:
    1. Planner  (Claude + thinking) → structured JSON plan
    2. Executor (Claude + thinking + tools) → comprehensive analysis text
       Tools: get_financial_csv, get_peers_csv, run_python_sandbox,
              read_document  ← calls Gemini 2.5 Flash-Lite internally
    3. Compiler (Claude + thinking, streaming) → HTML report

Public API (consumed by main.py):
    async def run_analysis(ticker: str, mode: str) -> str

Run via:
    python main.py --agent agent1
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

# Repo root = parent of agents/
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

load_dotenv(_ROOT / ".env")

from utils.db import (
    format_doc_index,
    get_company_info,
    get_documents,
    get_financial_csv,
    get_peers_csv,
)
from utils.axiom_logging import get_logger as _get_structured_logger
from utils.logger import RunLogger

_logger: RunLogger | None = None
_slog = None  # structured logger (axiom + stdout JSON)

# =============================================================================
# OpenRouter client + model config
# =============================================================================

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    timeout=httpx.Timeout(600.0, connect=30.0),
)

MODEL_CLAUDE  = "anthropic/claude-sonnet-4-6"
MODEL_GEMINI  = "google/gemini-2.5-flash-lite"

# AWS Bedrock routing + extended thinking budgets (tokens) per loop
_CLAUDE_BASE_ROUTING: dict[str, Any] = {
    "provider": {"order": ["Amazon Bedrock", "Anthropic"]},
}

def _claude_extra(budget_tokens: int) -> dict[str, Any]:
    """Build OpenRouter extra_body for Claude with thinking enabled."""
    return {
        **_CLAUDE_BASE_ROUTING,
        "thinking": {"type": "enabled", "budget_tokens": budget_tokens},
    }

THINKING_BUDGETS = {
    "planner":  8_000,   # plan is structured; enough to reason about industry + mode
    "executor": 20_000,  # most complex stage — needs deep reasoning across data + docs
    "compiler": 10_000,  # synthesis and HTML formatting
}

# Max tool-call iterations for the executor
MAX_EXEC_ITERATIONS = 30

# Max characters per Gemini doc response before truncating in executor payload
_MAX_DOC_RESULT_CHARS = 12_000

# Gemini's native PDF upload via OpenRouter — use pdf-text engine (free)
_PDF_PLUGIN = [{"id": "file-parser", "pdf": {"engine": "pdf-text"}}]

# PDFs larger than this are rejected by OpenRouter when base64-encoded in the
# request body (~10 MB raw → ~13 MB base64 → safe zone below typical limits)
_MAX_PDF_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

# =============================================================================
# Utilities: text extraction from thinking responses
# =============================================================================

def _extract_text_content(content: Any) -> str:
    """
    Extract plain text from a Claude message content.

    When extended thinking is enabled, content is a list of blocks:
      [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "..."}]
    When thinking is disabled or the response is simple, content is a string.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
            elif hasattr(block, "type") and getattr(block, "type") == "text":
                parts.append(getattr(block, "text", ""))
        return "".join(parts)
    return str(content)


# =============================================================================
# Python sandbox
# =============================================================================

def run_python_sandbox(code: str) -> str:
    """Execute Python code in a subprocess and return stdout. Timeout: 30s."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",   # explicit UTF-8 — avoids cp1252 mojibake on Windows
            timeout=30,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        return result.stdout or "(no output)" if result.returncode == 0 \
            else f"STDERR:\n{result.stderr[:1000]}"
    except subprocess.TimeoutExpired:
        return "ERROR: Python sandbox timed out after 30 seconds"
    except Exception as e:
        return f"ERROR: {e}"


# =============================================================================
# Gemini document reader — called as a tool by the executor
# =============================================================================

_GEMINI_SYSTEM = """\
You are a financial document analyst. You will receive an Indian company's
annual report, earnings call transcript, or other corporate document as a PDF,
plus a specific analysis task.

RULES:
- Answer ONLY what the task asks. Do not pad with generic commentary.
- Every finding must cite the exact page, section, or speaker quote.
- For management guidance: state exact numbers, timelines, and conditions given.
- For concall transcripts: attribute statements to the speaker (e.g. "CFO stated...").
- For annual reports: cite section names (e.g. "MD&A, p.45") and exact figures.
- Flag any discrepancy between stated guidance and what the financials show.
- Be concise but exhaustive on the specific task — do not omit relevant items.
"""


async def _gemini_read_document(url: str, task: str) -> str:
    """
    Download a PDF and send it natively to Gemini 2.5 Flash-Lite via OpenRouter.

    OpenRouter handles the PDF parsing (pdf-text engine, free). No PyMuPDF needed.
    This is the `read_document` tool available to the executor loop.
    """
    # Derive a clean filename from the URL (handles query-string URLs like ?Id=xxx)
    url_path = url.split("?")[0].rstrip("/")
    filename = url_path.split("/")[-1] or "document"

    print(f"  [Gemini] Downloading: {filename}", flush=True)
    if _logger:
        _logger.subsection(f"Gemini read_document — {filename}")
        _logger.info(f"URL: `{url}`")
        _logger.info(f"Task: {task}")

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=30.0),
            follow_redirects=True,
        ) as http:
            resp = await http.get(
                url, headers={"User-Agent": "Mozilla/5.0 (compatible; AIER/1.0)"}
            )
            resp.raise_for_status()
            pdf_bytes = resp.content
            content_type = resp.headers.get("content-type", "").lower()
    except Exception as e:
        err = f"(Document download failed: {e})"
        if _logger:
            _logger.error(f"Download failed for `{filename}`: {e}")
        return err

    # Validate that we actually received a PDF
    if "pdf" not in content_type:
        msg = (
            f"(Skipped: URL did not return a PDF — content-type: '{content_type}'. "
            f"This URL may be an HTML page or non-PDF document and cannot be read.)"
        )
        if _logger:
            _logger.error(f"Not a PDF: `{url}` → content-type: {content_type}")
        return msg

    # Ensure filename has .pdf extension
    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"

    # Reject PDFs that are too large to upload via base64 in the request body
    size_kb = len(pdf_bytes) / 1024
    if len(pdf_bytes) > _MAX_PDF_UPLOAD_BYTES:
        msg = (
            f"(Skipped: PDF is too large to upload ({size_kb:.0f} KB > "
            f"{_MAX_PDF_UPLOAD_BYTES // 1024 // 1024} MB limit). "
            f"Use a smaller document or a direct text source for this URL.)"
        )
        print(f"  [Gemini] Skipping {filename}: {size_kb:.0f} KB exceeds limit", flush=True)
        if _logger:
            _logger.error(f"PDF too large: `{filename}` = {size_kb:.0f} KB (limit {_MAX_PDF_UPLOAD_BYTES//1024} KB)")
        return msg

    b64 = base64.b64encode(pdf_bytes).decode("utf-8")
    data_url = f"data:application/pdf;base64,{b64}"

    print(f"  [Gemini] Sending {size_kb:.0f} KB to Gemini...", flush=True)
    if _logger:
        _logger.info(f"PDF size: {size_kb:.0f} KB — sending to `{MODEL_GEMINI}`")

    gemini_messages = [
        {"role": "system", "content": _GEMINI_SYSTEM},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"TASK:\n{task}"},
                {"type": "file", "file": {"filename": filename, "file_data": data_url}},
            ],
        },
    ]

    try:
        response = await client.chat.completions.create(
            model=MODEL_GEMINI,
            messages=gemini_messages,
            extra_body={"plugins": _PDF_PLUGIN},
        )
        result = response.choices[0].message.content or "(no response from Gemini)"
    except Exception as e:
        result = f"(Gemini document read failed: {e})"
        if _logger:
            _logger.error(f"Gemini call failed for `{filename}`: {e}")

    print(f"  [Gemini] Done: {len(result):,} chars returned", flush=True)
    if _logger:
        _logger.tool_result(f"read_document({filename})", result)

    if len(result) > _MAX_DOC_RESULT_CHARS:
        result = (
            result[:_MAX_DOC_RESULT_CHARS]
            + f"\n\n... [Gemini response truncated — original {len(result):,} chars] ..."
        )
    return result


# =============================================================================
# Tool definitions & dispatch for the executor loop
# =============================================================================

EXECUTOR_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_financial_csv",
            "description": (
                "Fetch one or more financial statement tables for a ticker as CSV strings. "
                "Each CSV has a unit annotation on line 1 (e.g. '# Unit: INR Crores'). "
                "Always call this before any numerical analysis."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "e.g. 'RELIANCE'"},
                    "tables": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Valid values: quarterly_results, profit_loss, "
                            "balance_sheet, cash_flow, ratios, shareholding"
                        ),
                    },
                },
                "required": ["ticker", "tables"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_peers_csv",
            "description": (
                "Fetch sector peer comparison data for a ticker as CSV. "
                "Use this for peer benchmarking and relative valuation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python_sandbox",
            "description": (
                "Execute Python code and return stdout. pandas and numpy are available. "
                "Use for ALL numerical calculations — never estimate numbers in prose. "
                "Always print() your results."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to run. Must use print() to output results.",
                    },
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": (
                "Read a large annual report, earnings call transcript, or other corporate "
                "PDF using Gemini 2.5 Flash-Lite (1M context window). "
                "Provide the exact PDF URL and a specific analysis task describing "
                "what to extract. Use this for ANY document analysis — do not attempt "
                "to analyze PDF content yourself."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Direct URL to the PDF document.",
                    },
                    "task": {
                        "type": "string",
                        "description": (
                            "Specific extraction/analysis task. Be precise: "
                            "e.g. 'Extract all management guidance numbers from the FY25 "
                            "concall and list: metric, guided value, timeframe, actual result.'"
                        ),
                    },
                },
                "required": ["url", "task"],
            },
        },
    },
]

TOOL_DISPATCH: dict[str, Any] = {
    "get_financial_csv":  get_financial_csv,     # async
    "get_peers_csv":      get_peers_csv,          # async
    "run_python_sandbox": run_python_sandbox,     # sync
    "read_document":      _gemini_read_document,  # async
}


async def _dispatch_tool(name: str, args: dict) -> str:
    fn = TOOL_DISPATCH.get(name)
    if fn is None:
        return f"ERROR: Unknown tool '{name}'"
    try:
        if asyncio.iscoroutinefunction(fn):
            result = await fn(**args)
        else:
            result = fn(**args)
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
    except Exception as e:
        return f"ERROR calling {name}: {e}"


# =============================================================================
# Loop 1: Planner
# =============================================================================

_PLANNER_SYSTEM = """\
You are a hyper-specific financial analysis planner for Indian publicly listed
companies. You receive a company profile, a list of available documents, and
an analysis mode. Your output is a structured plan for a SINGLE expert executor
agent that will carry out the full analysis.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXECUTOR CAPABILITIES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The executor has access to:
  • get_financial_csv(ticker, tables)  — fetch financial tables as CSV
      Tables: quarterly_results, profit_loss, balance_sheet,
              cash_flow, ratios, shareholding
  • get_peers_csv(ticker)              — fetch sector peer comparison CSV
  • run_python_sandbox(code)           — run Python (pandas/numpy) for calculations
  • read_document(url, task)           — Gemini 2.5 Flash reads annual reports /
                                         earnings transcripts (1M context)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INDUSTRY SELF-IDENTIFICATION:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Read the sector breadcrumb and about text. Identify the industry and the
metrics that actually matter:
  - Banks/NBFCs → NIM, GNPA, CASA, credit cost, PCR, slippage
  - IT Services → EBIT margin, deal TCV, attrition, utilization
  - Pharma → R&D %, ANDA pipeline, US revenue %, FDA status
  - FMCG → volume growth, gross margin, ad spend, distribution reach
  - Capital Goods → order book/revenue ratio, execution rate, receivables days
  - Cement → volume (MT), realization/tonne, EBITDA/tonne, fuel cost
  - Auto → volume, ASP, EBITDA/vehicle, EV transition %
  For any other sector, derive the 5–7 most decision-relevant metrics from
  the company's own description.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ANTI-FLUFF RULES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- Every analysis task must name EXACT metrics, EXACT date ranges, and EXACT
  calculations. "Analyze the financials" is REJECTED.
- Every document task must specify what to extract with precision (e.g.
  "Extract each management guidance number from the FY25 concall — metric,
  guided value, timeframe, and whether it was achieved").
- Do not list redundant tasks. Each analysis area must be unique.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT — valid JSON only, no markdown fences:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{
  "goal": "One sentence: what this analysis must answer for the investor",
  "analysis_tasks": [
    "Task 1: specific metric / calculation / trend to compute from financial tables",
    "Task 2: ...",
    ...
  ],
  "documents_to_read": [
    {
      "url": "https://exact-pdf-url",
      "task": "Specific extraction task for this document"
    }
  ]
}

"analysis_tasks" should be 5–10 items covering the mode requirements.
"documents_to_read" should include only documents from the available list
that are genuinely relevant to the mode — do not pad with every document.
"""

_PLANNER_MODE_INSTRUCTIONS: dict[str, str] = {
    "full_report": """\
MODE: full_report
Comprehensive investment research. analysis_tasks must cover ALL of:
- 5Y and 10Y revenue, PAT, and operating margin CAGR
- Return ratios: ROCE, ROE, ROIC trend over 10 years
- FCF vs PAT divergence each year (earnings quality)
- Balance sheet health: D/E, interest coverage, net debt trajectory
- Industry-specific KPIs (see self-identification above)
- Peer benchmarking on the 3–4 most important metrics for this sector
- Any red-flag metric showing deterioration

documents_to_read should include the most recent annual report (MD&A,
management guidance, capex plans, risk factors) and the most recent
concall transcript (exact guidance numbers, management tone, analyst concerns).
""",

    "risk_analysis": """\
MODE: risk_analysis
Risk-focused plan. Every task must surface something that could harm the investor.
analysis_tasks must cover:
- D/E trend, interest coverage trend, debt-to-EBITDA
- FCF vs PAT each year — flag years with large negative divergence
- Working capital: receivables days, inventory days, creditor days trend
- Promoter pledging trend from shareholding table
- Other income as % of PBT — flag if core business is weak
- Contingent liabilities and off-balance-sheet exposure if available

documents_to_read: annual report risk factors, related-party transactions,
auditor observations/qualifications, contingent liabilities note.
Each identified risk must be rated High/Medium/Low with supporting data.
""",

    "valuation": """\
MODE: valuation
Deep valuation analysis. analysis_tasks must cover:
- Historical P/E, P/B, EV/EBITDA, and P/FCF — current vs 5Y median vs 10Y median
- Intrinsic value estimate: run a 3-scenario DCF (bear/base/bull) using
  actual FCF from cash_flow table and reasonable growth assumptions
- Earnings yield vs 10Y G-Sec yield (current and historical)
- Peer valuation comparison: this stock vs sector peers on P/E, EV/EBITDA, P/B
- Margin of safety: % discount/premium to intrinsic value

documents_to_read: most recent annual report (management's own capex and
growth guidance for DCF inputs), most recent concall (near-term guidance).
""",

    "peer_comparison": """\
MODE: peer_comparison
Peer benchmarking plan. analysis_tasks must cover:
- Rank this company vs all sector peers on: P/E, P/B, EV/EBITDA, Market Cap
- Operating margin, ROE, ROCE, revenue CAGR vs peers
- Debt position: D/E and interest coverage vs peers
- Industry-specific KPIs: rank on the 3–4 metrics that matter most for this sector
- Identify where this company has a clear advantage and where it lags

documents_to_read: optional — only if concall or annual report contains
explicit competitor benchmarking data or market share discussion.
""",

    "buffett_audit": """\
MODE: buffett_audit
Warren Buffett-style 10-year management audit. analysis_tasks must cover:
- 10Y ROCE and ROE trajectory: is the business a compounder?
- Capital allocation: CAPEX/Depreciation ratio, FCF retained vs returned to shareholders
- Debt trajectory: did management use debt wisely or lever up?
- Moat indicators: gross margin trend, pricing power, market share (if estimable)
- Management track record: revenue/PAT CAGR vs its own historical projections

documents_to_read: PRIORITIZE past annual reports (last 5–10 years) to track:
- Each year's chairman/MD letter promises vs actual outcomes
- Specific guidance numbers given vs delivered
- Repeated risk warnings — were they addressed?
- Strategic priorities stated vs resource allocation shown in financials
Include at least 3–5 annual reports spanning the available history.
""",
}


async def run_planner(
    ticker: str,
    mode: str,
    company_info: str,
    doc_index: str,
) -> dict:
    """Loop 1: Produce a structured JSON plan. Raises ValueError on parse failure."""
    mode_instructions = _PLANNER_MODE_INSTRUCTIONS.get(
        mode, _PLANNER_MODE_INSTRUCTIONS["full_report"]
    )
    system = _PLANNER_SYSTEM + "\n\n" + mode_instructions

    user_message = (
        f"TICKER: {ticker}\n"
        f"MODE: {mode}\n\n"
        f"<company_info>\n{company_info}\n</company_info>\n\n"
        f"<available_documents>\n{doc_index}\n</available_documents>"
    )

    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": user_message},
    ]
    extra_body = _claude_extra(THINKING_BUDGETS["planner"])

    if _logger:
        _logger.llm_request("planner", MODEL_CLAUDE, messages, extra_body)

    response = await client.chat.completions.create(
        model=MODEL_CLAUDE,
        messages=messages,
        extra_body=extra_body,
    )
    raw_content = response.choices[0].message.content
    raw = _extract_text_content(raw_content)

    if _logger:
        _logger.llm_response("planner", raw_content)

    # Strip accidental markdown fences
    clean = raw.strip()
    if clean.startswith("```"):
        lines = clean.split("\n")
        clean = "\n".join(lines[1:])
        if clean.rstrip().endswith("```"):
            clean = clean.rstrip()[:-3]

    try:
        plan = json.loads(clean)
    except json.JSONDecodeError as exc:
        if _logger:
            _logger.error(f"Planner returned non-JSON: {raw[:300]}")
        raise ValueError(f"Planner returned non-JSON:\n{raw[:600]}") from exc

    if "analysis_tasks" not in plan or "goal" not in plan:
        if _logger:
            _logger.error(f"Planner JSON missing required keys: {raw[:300]}")
        raise ValueError(f"Planner JSON missing required keys:\n{raw[:600]}")

    if _logger:
        _logger.info(f"Plan: **{len(plan.get('analysis_tasks', []))}** analysis tasks, "
                     f"**{len(plan.get('documents_to_read', []))}** documents")
        _logger.info(f"Goal: {plan.get('goal', '?')}")
        tasks_list = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(plan.get("analysis_tasks", [])))
        _logger.subsection("Plan — analysis_tasks")
        _logger._emit(f"```\n{tasks_list}\n```")
        docs = plan.get("documents_to_read", [])
        if docs:
            _logger.subsection("Plan — documents_to_read")
            for d in docs:
                _logger._emit(f"- `{d.get('url', '?')}`\n  - Task: {d.get('task', '?')}")

    return plan


# =============================================================================
# Loop 2: Executor (single Claude agent with tools incl. Gemini)
# =============================================================================

_EXECUTOR_SYSTEM = """\
You are an elite financial analyst for Indian publicly listed companies.
You have been given a structured analysis plan. Execute it completely and
precisely using your available tools.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
YOUR TOOLS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. get_financial_csv(ticker, tables)
   Load financial data before any analysis. Tables available:
   quarterly_results, profit_loss, balance_sheet, cash_flow, ratios, shareholding

2. get_peers_csv(ticker)
   Load sector peer comparison data for benchmarking.

3. run_python_sandbox(code)
   Run Python (pandas + numpy) for ALL numerical calculations.
   Never estimate or round figures — always compute from the actual CSV data.
   Always print() your results.

4. read_document(url, task)
   Delegates to Gemini 2.5 Flash-Lite (1M context) to read a full PDF.
   Use for annual reports, earnings call transcripts, and any large document.
   Provide a precise task describing what to extract.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXECUTION RULES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- Load all required financial tables FIRST with get_financial_csv.
- Use run_python_sandbox for every numerical calculation — no mental math.
- Use read_document for every PDF/document in the plan — do not skip documents.
- Read ALL documents in the plan before writing your final analysis.
- Cover every item in analysis_tasks. Do not skip any.
- Every finding must cite: the table/document it came from, the exact figure,
  and the year/period. Example: "Revenue grew from ₹X Cr (FY20) to ₹Y Cr (FY25),
  a CAGR of Z% [source: profit_loss table, Python calculation]".
- Flag anomalies, divergences, and red flags explicitly.
- Do NOT pad with generic commentary. If a metric is stable, say it in one line.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FINAL OUTPUT:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
After completing all tool calls, write a structured, detailed analysis report
in plain text with clear section headers. This will be passed to a compiler
that formats it into HTML — so use clear structure (## Section, ### Subsection,
bullet points, tables in markdown format) but keep it factual and dense.
"""


async def run_executor(ticker: str, mode: str, plan: dict) -> str:
    """
    Loop 2: Single Claude agent that executes the plan using tools.

    Uses extended thinking so Claude can reason deeply across data and documents
    before each tool call and in the final synthesis.
    """
    goal = plan.get("goal", f"{mode} analysis for {ticker}")
    analysis_tasks = plan.get("analysis_tasks", [])
    documents_to_read = plan.get("documents_to_read", [])

    tasks_block = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(analysis_tasks))
    docs_block  = "\n".join(
        f"  - URL: {d['url']}\n    Task: {d['task']}"
        for d in documents_to_read
    ) if documents_to_read else "  (no documents specified)"

    user_message = (
        f"TICKER: {ticker}\n"
        f"MODE: {mode}\n"
        f"GOAL: {goal}\n\n"
        f"ANALYSIS TASKS (complete all of these):\n{tasks_block}\n\n"
        f"DOCUMENTS TO READ (use read_document for each):\n{docs_block}\n\n"
        "Execute the full plan now. Use your tools systematically."
    )

    msgs: list[dict] = [
        {"role": "system", "content": _EXECUTOR_SYSTEM},
        {"role": "user",   "content": user_message},
    ]

    extra_body = _claude_extra(THINKING_BUDGETS["executor"])

    if _logger:
        _logger.llm_request("executor (initial)", MODEL_CLAUDE, msgs, extra_body)

    print(f"[agent1] Executor running (up to {MAX_EXEC_ITERATIONS} tool calls)...")

    for iteration in range(MAX_EXEC_ITERATIONS):
        response = await client.chat.completions.create(
            model=MODEL_CLAUDE,
            messages=msgs,  # type: ignore[arg-type]
            tools=EXECUTOR_TOOLS,
            tool_choice="auto",
            extra_body=extra_body,
        )
        message = response.choices[0].message

        # No tool calls → final analysis text produced
        if not message.tool_calls:
            print(f"[agent1] Executor finished after {iteration} tool calls")
            if _logger:
                _logger.llm_response("executor (final)", message.content)
            return _extract_text_content(message.content)

        # Log the response (tool calls requested, no final text yet)
        if _logger:
            _logger.llm_response("executor", message.content, had_tool_calls=True)

        # Preserve the full assistant message (thinking blocks + tool_calls)
        msgs.append(message.model_dump(exclude_unset=True))  # type: ignore[arg-type]

        # Log and execute each tool call
        tool_names = [tc.function.name for tc in message.tool_calls]
        print(f"  [{iteration+1}] Tools: {', '.join(tool_names)}", flush=True)

        doc_calls   = [tc for tc in message.tool_calls if tc.function.name == "read_document"]
        other_calls = [tc for tc in message.tool_calls if tc.function.name != "read_document"]

        results: dict[str, str] = {}

        # Log all tool calls before executing
        if _logger:
            for tc in message.tool_calls:
                _logger.tool_call(
                    iteration + 1,
                    tc.function.name,
                    json.loads(tc.function.arguments),
                )

        # Run non-document tools in parallel
        if other_calls:
            parallel_results = await asyncio.gather(*[
                _dispatch_tool(tc.function.name, json.loads(tc.function.arguments))
                for tc in other_calls
            ])
            for tc, res in zip(other_calls, parallel_results):
                results[tc.id] = res
                if _logger:
                    _logger.tool_result(tc.function.name, res)

        # Run document reads sequentially (Gemini is already slow/concurrent)
        for tc in doc_calls:
            res = await _dispatch_tool(tc.function.name, json.loads(tc.function.arguments))
            results[tc.id] = res
            # tool_result for read_document is logged inside _gemini_read_document

        # Append tool results in the original call order
        for tc in message.tool_calls:
            msgs.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": results[tc.id],
            })

    # Exceeded iterations — force a final text answer
    print("[agent1] Executor hit max iterations — forcing final response")
    if _logger:
        _logger.info("⚠️ Executor hit MAX_EXEC_ITERATIONS — forcing final response without tools")
    response = await client.chat.completions.create(
        model=MODEL_CLAUDE,
        messages=msgs,  # type: ignore[arg-type]
        extra_body=extra_body,
    )
    final_content = response.choices[0].message.content
    if _logger:
        _logger.llm_response("executor (forced final)", final_content)
    return _extract_text_content(final_content)


# =============================================================================
# Loop 3: Compiler (streaming HTML output)
# =============================================================================

_COMPILER_SYSTEM = """\
You are an expert financial report designer and editor.
You receive a raw analytical text produced by a financial analyst.
Your job is to compile it into a single, beautiful, self-contained HTML report.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CONTENT RULES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- Preserve ALL numbers, citations, and sourced claims exactly as given.
- Do NOT add information that is not in the analysis text.
- Do NOT soften findings. If the analyst flagged a red flag, keep it prominent.
- Remove any meta-commentary like "the executor completed..." or tool call logs.
- Correct minor grammar/formatting issues without changing meaning.
- Organize the content into logical sections with clear headers.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HTML REQUIREMENTS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- Output a COMPLETE, self-contained HTML file (no external CSS/JS links).
- All CSS inline in a <style> tag in the <head>.
- Dark mode is optional but clean typography is mandatory.
- Use:
    • <h1> for report title (company name + mode)
    • <h2> for major sections
    • <h3> for subsections
    • <table> with proper <thead>/<tbody> for tabular data
    • <ul>/<li> for bullet lists
    • A colour-coded badge/tag for risk ratings (red=High, amber=Medium, green=Low)
    • A sticky top-bar summary with 3–5 key takeaways
- Output ONLY the HTML — no markdown fences, no prose before/after.
"""


async def run_compiler(
    ticker: str,
    mode: str,
    goal: str,
    analysis_text: str,
) -> str:
    """Loop 3: Stream HTML from Claude with thinking enabled."""
    user_message = (
        f"COMPANY: {ticker}\n"
        f"MODE: {mode}\n"
        f"GOAL: {goal}\n\n"
        f"ANALYSIS TO COMPILE:\n\n{analysis_text}"
    )

    msgs: list[dict] = [
        {"role": "system", "content": _COMPILER_SYSTEM},
        {"role": "user",   "content": user_message},
    ]
    extra_body = _claude_extra(THINKING_BUDGETS["compiler"])

    if _logger:
        _logger.llm_request("compiler", MODEL_CLAUDE, msgs, extra_body)

    print("[agent1] Compiler streaming", end="", flush=True)
    chunks: list[str] = []
    char_count = 0

    stream = await client.chat.completions.create(
        model=MODEL_CLAUDE,
        messages=msgs,  # type: ignore[arg-type]
        stream=True,
        extra_body=extra_body,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            chunks.append(delta)
            char_count += len(delta)
            if char_count % 500 < len(delta):
                print(".", end="", flush=True)

    print()  # newline after dots
    html = "".join(chunks).strip()

    # Strip any accidental markdown fences
    if html.startswith("```"):
        lines = html.split("\n")
        html = "\n".join(lines[1:])
        if html.rstrip().endswith("```"):
            html = html.rstrip()[:-3]

    if _logger:
        _logger.info(f"Compiler produced **{len(html):,}** chars of HTML")

    return html


# =============================================================================
# Public entry point (consumed by main.py)
# =============================================================================

async def run_analysis(ticker: str, mode: str, *, request_id: str | None = None) -> str:
    """
    Run the three-loop pipeline for a given ticker and mode.

    Returns an HTML report string.
    Raises ValueError if the ticker is not found in the DB or the planner
    returns invalid JSON.
    """
    global _logger, _slog

    ticker = ticker.upper()
    _logger = RunLogger.for_run(ticker, mode, agent_name="agent1", request_id=request_id)
    _slog = _get_structured_logger("agent1", request_id=request_id or "", ticker=ticker, mode=mode, agent="agent1")

    print(f"[agent1] Log → {_logger.path}")
    print(f"[agent1] Starting: {ticker} / {mode}")
    _slog.info("Pipeline started", extra={"event": "phase_change", "phase": "prefetch"})

    _logger.section("Pre-fetch")

    company_info, documents = await asyncio.gather(
        get_company_info(ticker),
        get_documents(ticker),
    )

    if not company_info:
        _logger.error(f"Ticker '{ticker}' not found in database")
        _slog.error("Ticker not found", extra={"event": "phase_change", "phase": "failed"})
        raise ValueError(
            f"Ticker '{ticker}' not found in the database. "
            "Run the scraper to populate it first."
        )

    doc_index = format_doc_index(documents)
    _logger.info(f"Company info: **{len(company_info):,}** chars")
    _logger.info(f"Documents available: **{len(documents)}**")
    _logger.subsection("Document index")
    _logger._emit(f"```\n{doc_index}\n```")
    print(f"[agent1] Pre-fetch done: {len(documents)} documents")

    # --- Loop 1: Plan ---
    _logger.section("Loop 1 — Planner")
    _slog.info("Planner started", extra={"event": "phase_change", "phase": "planner"})
    print("[agent1] Loop 1 — Planner (Claude + thinking)...")
    plan = await run_planner(ticker, mode, company_info, doc_index)

    goal = plan.get("goal", f"{mode} analysis for {ticker}")
    n_tasks = len(plan.get("analysis_tasks", []))
    n_docs  = len(plan.get("documents_to_read", []))
    print(f"[agent1] Plan: {n_tasks} analysis tasks, {n_docs} documents to read")
    print(f"[agent1] Goal: {goal}")

    # --- Loop 2: Execute ---
    _logger.section("Loop 2 — Executor")
    _slog.info("Executor started", extra={"event": "phase_change", "phase": "executor"})
    print("[agent1] Loop 2 — Executor (Claude + thinking + tools)...")
    analysis_text = await run_executor(ticker, mode, plan)
    _logger.info(f"Executor produced **{len(analysis_text):,}** chars of analysis")
    print(f"[agent1] Analysis: {len(analysis_text):,} chars")

    # --- Loop 3: Compile ---
    _logger.section("Loop 3 — Compiler")
    _slog.info("Compiler started", extra={"event": "phase_change", "phase": "compiler"})
    print("[agent1] Loop 3 — Compiler (Claude + thinking, streaming)...")
    html = await run_compiler(ticker, mode, goal, analysis_text)
    print(f"[agent1] Report compiled: {len(html):,} chars")

    _logger.done(f"HTML report: **{len(html):,}** chars")
    _slog.info("Pipeline complete", extra={"event": "phase_change", "phase": "done"})
    return html
