"""
agent.py — Pipeline implementation: planner → parallel workers → compiler.

Public API (imported by main.py):
    run_analysis(ticker: str, mode: str) -> str
        Runs the full pipeline and returns an HTML report string.

Architecture:
    run_analysis(ticker, mode)
        │
        ├─ Pre-fetch: get_company_info() + get_documents()   (db.py)
        │
        ├─     run_planner()       → JSON plan { goal, workers }
    │   Model: anthropic/claude-sonnet-4-6 via AWS Bedrock (OpenRouter) + thinking
    │
    ├─ asyncio.gather()    → all workers in parallel
    │   ├─ run_math_worker()    deepseek/deepseek-v3.2 + reasoning (max_tokens budget)
    │   │   Tool loop: get_financial_csv / get_peers_csv / run_python_sandbox
    │   │   (run_python_sandbox = local subprocess; pandas/numpy from app venv)
    │   └─ run_doc_reader()    google/gemini-2.5-flash-lite
    │       PDFs sent directly to Gemini (no PyMuPDF); content-type and size validated
    │
    └─ run_compiler()      → HTML string (financial report writer style)
        Model: anthropic/claude-sonnet-4-6 via AWS Bedrock (OpenRouter) + thinking

To swap in a different pipeline, create agentN.py that also exports
run_analysis(ticker, mode) -> str and run: python main.py --agent agentN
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

# Repo root = parent of agents/ (this directory)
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
from utils.prompt_templates import (
    COMPILER_SYSTEM,
    DOC_READER_SYSTEM,
    MATH_WORKER_SYSTEM,
    PLANNER_MODE_SUFFIX,
    PLANNER_SYSTEM_BASE,
)

_logger: RunLogger | None = None
_slog = None  # structured logger (axiom + stdout JSON)

# =============================================================================
# OpenRouter client
# =============================================================================

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    # Per-request connect timeout + read timeout.
    # Compiler generates long HTML — give it 10 minutes.
    # connect=30s prevents hanging on a dead TCP connection.
    timeout=httpx.Timeout(600.0, connect=30.0),
)

# Provider routing: prefer AWS Bedrock for Claude, fall back to Anthropic
_CLAUDE_BASE_ROUTING: dict[str, Any] = {
    "provider": {"order": ["Amazon Bedrock", "Anthropic"]},
}


def _claude_extra(budget_tokens: int) -> dict[str, Any]:
    """OpenRouter extra_body for Claude Sonnet 4.6 with extended thinking enabled."""
    return {
        **_CLAUDE_BASE_ROUTING,
        "thinking": {"type": "enabled", "budget_tokens": budget_tokens},
    }


# Thinking/reasoning token budgets per agent
THINKING_BUDGETS = {
    "planner":  8_000,   # reason about industry, mode, worker design
    "compiler": 10_000,  # synthesis and HTML
}
REASONING_BUDGET_MATH = 15_000  # DeepSeek V3.2 reasoning tokens for math workers

MODELS = {
    "planner":    "anthropic/claude-sonnet-4-6",
    "compiler":   "anthropic/claude-sonnet-4-6",
    "math":       "deepseek/deepseek-v3.2",
    "doc_reader": "google/gemini-2.5-flash-lite",
}

# Maximum tool-call iterations per worker to prevent infinite loops
MAX_TOOL_ITERATIONS = 10


def _extract_text_content(content: Any) -> str:
    """
    Extract plain text from a message content (Claude with thinking).

    When extended thinking is enabled, content can be a list of blocks:
      [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "..."}]
    When disabled or simple response, content is a string.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif hasattr(block, "type") and getattr(block, "type") == "text":
                parts.append(getattr(block, "text", ""))
        return "".join(parts)
    return str(content)


def _extract_json_object(text: str) -> str | None:
    """
    Extract the first complete JSON object ({...}) from text.
    Use when the model outputs reasoning before the JSON; finds matching braces.
    """
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    quote = None
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == "\\" and in_string:
            escape = True
            continue
        if not in_string:
            if c in ('"', "'"):
                in_string = True
                quote = c
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        elif c == quote:
            in_string = False
    return None


# =============================================================================
# Python sandbox (local subprocess with pandas/numpy from app venv)
# =============================================================================

# Optional: set PYTHON_SANDBOX_PATH to a Python executable with pandas/numpy
# (e.g. a dedicated venv). If unset, uses sys.executable (same venv as this app).
_SANDBOX_TIMEOUT = 60


def run_python_sandbox(code: str) -> str:
    """
    Execute Python code in a local subprocess and return stdout.

    Uses the same Python as this process (or PYTHON_SANDBOX_PATH if set).
    pandas and numpy are available — install them in the app venv (see requirements.txt).
    Timeout: 60 seconds.
    """
    python_exe = os.getenv("PYTHON_SANDBOX_PATH", sys.executable)
    try:
        result = subprocess.run(
            [python_exe, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=_SANDBOX_TIMEOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        if result.returncode == 0:
            return result.stdout or "(no output)"
        return f"STDERR:\n{result.stderr[:1000]}"
    except subprocess.TimeoutExpired:
        return f"ERROR: Python sandbox timed out after {_SANDBOX_TIMEOUT} seconds"
    except Exception as e:
        return f"ERROR: {e}"


# =============================================================================
# Tool definitions (OpenAI function-calling JSON schema)
# =============================================================================

MATH_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_financial_csv",
            "description": (
                "Fetch one or more financial statement tables for a ticker as CSV strings. "
                "Each CSV has a unit annotation comment on line 1 (e.g. '# Unit: INR Crores'). "
                "Call this before any analysis to load actual data."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Company ticker symbol, e.g. 'ANGELONE'",
                    },
                    "tables": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of table names to fetch. Valid values: "
                            "quarterly_results, profit_loss, balance_sheet, "
                            "cash_flow, ratios, shareholding"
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
                "Fetch the sector peer comparison data for a ticker as a CSV string. "
                "Columns include ticker, name, CMP, P/E, Market Cap, and other metrics "
                "available on Screener.in for this sector."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Company ticker symbol",
                    },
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
                "Execute Python code and return the printed output (stdout). "
                "pandas and numpy are available. Use this for ALL numerical calculations — "
                "never estimate numbers in prose. Always print() your results."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute. Must use print() to produce output.",
                    },
                },
                "required": ["code"],
            },
        },
    },
]

# Maps tool name → callable. get_financial_csv and get_peers_csv are async.
# run_python_sandbox is sync (subprocess).
TOOL_DISPATCH: dict[str, Any] = {
    "get_financial_csv":  get_financial_csv,   # async
    "get_peers_csv":      get_peers_csv,        # async
    "run_python_sandbox": run_python_sandbox,   # sync
}


# =============================================================================
# Core LLM call with tool-calling loop
# =============================================================================

async def _dispatch_tool(name: str, args: dict) -> str:
    """Execute a single tool call and return the result as a string."""
    fn = TOOL_DISPATCH.get(name)
    if fn is None:
        return f"ERROR: Unknown tool '{name}'"
    try:
        if asyncio.iscoroutinefunction(fn):
            result = await fn(**args)
        else:
            result = fn(**args)
        # Serialize result to string for the model
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)
    except Exception as e:
        return f"ERROR calling {name}: {e}"


async def call_with_tools(
    system: str,
    messages: list[ChatCompletionMessageParam],
    model: str,
    tools: list[dict] | None = None,
    extra_body: dict | None = None,
    logger: RunLogger | None = None,
    log_scope: str | None = None,
) -> str:
    """
    Call the model with an optional tool-calling loop.

    Iterates until the model produces a final text response (no more tool_calls).
    Returns the final text content string.
    When logger is set, logs each LLM request/response and tool call/result.
    """
    # Build the full message list once: system message first (if provided),
    # then the caller's messages. Never mutate the caller's list.
    msgs: list[dict] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.extend(messages)  # type: ignore[arg-type]

    base_kwargs: dict[str, Any] = {"model": model}
    if tools:
        base_kwargs["tools"] = tools
        base_kwargs["tool_choice"] = "auto"
    if extra_body:
        base_kwargs["extra_body"] = extra_body

    scope = log_scope or "math_worker"

    for iteration in range(MAX_TOOL_ITERATIONS):
        if logger and iteration == 0:
            logger.llm_request(scope, model, msgs, extra_body)

        response = await client.chat.completions.create(
            **base_kwargs, messages=msgs
        )
        message = response.choices[0].message

        # No tool calls → we have the final answer
        if not message.tool_calls:
            if logger:
                logger.llm_response(scope, message.content)
            return message.content or ""

        if logger:
            logger.llm_response(scope, message.content, had_tool_calls=True)
            for tc in message.tool_calls:
                logger.tool_call(
                    iteration + 1,
                    tc.function.name,
                    json.loads(tc.function.arguments),
                )

        # Append assistant message with tool_calls to conversation history
        msgs.append(message.model_dump(exclude_unset=True))  # type: ignore[arg-type]

        # Execute all tool calls in parallel
        tool_results = await asyncio.gather(
            *[
                _dispatch_tool(
                    tc.function.name,
                    json.loads(tc.function.arguments),
                )
                for tc in message.tool_calls
            ]
        )

        if logger:
            for tc, result_str in zip(message.tool_calls, tool_results):
                logger.tool_result(tc.function.name, result_str)

        # Append one tool result message per call
        for tc, result_str in zip(message.tool_calls, tool_results):
            msgs.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result_str,
            })

    # Exceeded max iterations — force a final text answer without tools
    if logger:
        logger.info("Max tool iterations reached — forcing final response")
    final_kwargs = {"model": model, "messages": msgs}
    if extra_body:
        final_kwargs["extra_body"] = extra_body
    response = await client.chat.completions.create(**final_kwargs)
    final_content = response.choices[0].message.content
    if logger:
        logger.llm_response(scope, final_content)
    return final_content or ""


# =============================================================================
# Doc reader: send PDFs directly to Gemini (no PyMuPDF)
# =============================================================================

_PDF_PLUGIN = [{"id": "file-parser", "pdf": {"engine": "pdf-text"}}]
_MAX_PDF_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


async def _gemini_read_pdf(pdf_url: str, task: str) -> str:
    """
    Download a PDF, validate content-type and size, send to Gemini 2.5 Flash-Lite.
    Returns extraction text or an error message string.
    """
    url_path = pdf_url.split("?")[0].rstrip("/")
    filename = url_path.split("/")[-1] or "document"

    if _logger:
        _logger.subsection(f"Gemini read_pdf — {filename}")
        _logger.info(f"URL: `{pdf_url}`")
        _logger.info(f"Task: {task[:200]}{'…' if len(task) > 200 else ''}")

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=30.0),
            follow_redirects=True,
        ) as http:
            resp = await http.get(
                pdf_url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; AIER/1.0)"},
            )
            resp.raise_for_status()
            pdf_bytes = resp.content
            content_type = resp.headers.get("content-type", "").lower()
    except Exception as e:
        return f"(Document download failed: {e})"

    if "pdf" not in content_type:
        return (
            f"(Skipped: URL did not return a PDF — content-type: '{content_type}'. "
            "This URL may be an HTML page or non-PDF document.)"
        )

    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"

    if len(pdf_bytes) > _MAX_PDF_UPLOAD_BYTES:
        size_mb = len(pdf_bytes) / 1024 / 1024
        return (
            f"(Skipped: PDF too large to upload ({size_mb:.1f} MB > 10 MB limit). "
            "Use a smaller document or a direct text source.)"
        )

    b64 = base64.b64encode(pdf_bytes).decode("utf-8")
    data_url = f"data:application/pdf;base64,{b64}"

    try:
        response = await client.chat.completions.create(
            model=MODELS["doc_reader"],
            messages=[
                {"role": "system", "content": DOC_READER_SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"TASK:\n{task}"},
                        {"type": "file", "file": {"filename": filename, "file_data": data_url}},
                    ],
                },
            ],
            extra_body={"plugins": _PDF_PLUGIN},
        )
        result = response.choices[0].message.content or "(No response from document reader)"
        if _logger:
            _logger.tool_result(f"read_pdf({filename})", result)
        return result
    except Exception as e:
        err = f"(Document read failed: {e})"
        if _logger:
            _logger.error(f"Gemini read_pdf failed for {filename}: {e}")
        return err


# =============================================================================
# Pipeline step: Planner
# =============================================================================

async def run_planner(
    ticker: str,
    mode: str,
    company_info: str,
    doc_index: str,
) -> dict:
    """
    Run the planner agent. Returns the parsed JSON plan dict.

    Raises ValueError if the planner output cannot be parsed as JSON.
    Uses a direct completion call (same as agent1) so thinking stays in the
    thinking block and only JSON appears in the text response.
    """
    mode_suffix = PLANNER_MODE_SUFFIX.get(
        mode,
        PLANNER_MODE_SUFFIX["full_report"],
    )
    system = PLANNER_SYSTEM_BASE + "\n\n" + mode_suffix

    user_message = (
        f"TICKER: {ticker}\n"
        f"MODE: {mode}\n\n"
        f"<company_info>\n{company_info}\n</company_info>\n\n"
        f"<available_documents>\n{doc_index}\n</available_documents>"
    )

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_message},
    ]
    extra_body = _claude_extra(THINKING_BUDGETS["planner"])

    if _logger:
        _logger.llm_request("planner", MODELS["planner"], messages, extra_body)

    response = await client.chat.completions.create(
        model=MODELS["planner"],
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
    except json.JSONDecodeError:
        # Model may have output reasoning before the JSON; extract first {...} object
        json_str = _extract_json_object(raw)
        if json_str:
            try:
                plan = json.loads(json_str)
            except json.JSONDecodeError as exc:
                if _logger:
                    _logger.error(f"Planner returned non-JSON: {raw[:300]}")
                raise ValueError(
                    f"Planner returned non-JSON output:\n{raw[:600]}"
                ) from exc
        else:
            if _logger:
                _logger.error(f"Planner returned non-JSON: {raw[:300]}")
            raise ValueError(
                f"Planner returned non-JSON output:\n{raw[:600]}"
            )

    if "workers" not in plan or not isinstance(plan["workers"], list):
        if _logger:
            _logger.error("Planner JSON missing 'workers' list")
        raise ValueError(f"Planner JSON missing 'workers' list:\n{raw[:600]}")

    if _logger:
        workers_list = plan.get("workers", [])
        _logger.info(f"Plan: **{len(workers_list)}** workers — {plan.get('goal', '')}")
        for w in workers_list:
            _logger.info(f"  - {w.get('type', '?')}: {w.get('name', 'unnamed')}")

    return plan


# =============================================================================
# Pipeline step: Math worker
# =============================================================================

async def run_math_worker(spec: dict, ticker: str) -> dict:
    """
    Run a math_complex_reasoning worker.

    The worker has access to get_financial_csv, get_peers_csv, and
    run_python_sandbox. It loops until it produces a final text response.
    """
    name = spec.get("name", "Math Worker")
    task = spec.get("task", "")
    tables_hint = spec.get("tables_needed", [])

    tables_hint_str = ""
    if tables_hint:
        tables_hint_str = (
            f"\nSuggested tables to load: {', '.join(tables_hint)}"
            f"\nCall get_financial_csv(ticker='{ticker}', tables={tables_hint!r}) first."
        )

    user_message = (
        f"TICKER: {ticker}\n"
        f"WORKER: {name}\n\n"
        f"TASK:\n{task}"
        f"{tables_hint_str}"
    )

    try:
        result_text = await call_with_tools(
            system=MATH_WORKER_SYSTEM,
            messages=[{"role": "user", "content": user_message}],
            model=MODELS["math"],
            tools=MATH_TOOLS,
            extra_body={"reasoning": {"enabled": True, "max_tokens": REASONING_BUDGET_MATH}},
            logger=_logger,
            log_scope=name,
        )
        if _logger:
            _logger.info(f"Math worker **{name}** produced **{len(result_text):,}** chars")
        return {
            "worker": name,
            "type": "math_complex_reasoning",
            "task": task,
            "result": result_text,
            "success": True,
        }
    except Exception as e:
        if _logger:
            _logger.error(f"Math worker {name} failed: {e}")
        return {
            "worker": name,
            "type": "math_complex_reasoning",
            "task": task,
            "result": f"Worker failed: {e}",
            "success": False,
        }


# =============================================================================
# Pipeline step: Doc reader worker
# =============================================================================

async def run_doc_reader(spec: dict) -> dict:
    """
    Run a doc_reader worker.

    Each PDF is sent directly to Gemini 2.5 Flash-Lite (content-type and size
    validated). Results are concatenated into one worker result.
    """
    name = spec.get("name", "Doc Reader")
    task = spec.get("task", "")
    pdf_urls: list[str] = spec.get("pdf_urls", [])

    if not pdf_urls:
        if _logger:
            _logger.subsection(f"Doc reader — {name}")
            _logger.info("No PDF URLs provided")
        return {
            "worker": name,
            "type": "doc_reader",
            "task": task,
            "result": "No PDF URLs were provided for this worker.",
            "success": False,
        }

    if _logger:
        _logger.subsection(f"Doc reader — {name}")
        _logger.info(f"Processing **{len(pdf_urls)}** PDFs")

    # One Gemini call per PDF; concatenate results
    blocks = []
    for url in pdf_urls:
        label = url.split("?")[0].rstrip("/").split("/")[-1] or url
        extraction = await _gemini_read_pdf(url, task)
        blocks.append(f"=== DOCUMENT: {label} ===\nSource: {url}\n\n{extraction}")

    result_text = "\n\n".join(blocks)
    return {
        "worker": name,
        "type": "doc_reader",
        "task": task,
        "result": result_text,
        "success": True,
    }


# =============================================================================
# Pipeline step: Compiler
# =============================================================================

# Maximum characters per worker result sent to the compiler.
# Gemini outputs can be very long; truncating prevents a 100k-token payload
# that stalls the compiler for minutes.
_MAX_RESULT_CHARS = 8_000


async def run_compiler(
    goal: str,
    worker_results: list[Any],
    ticker: str,
    mode: str,
    company_info: str = "",
) -> str:
    """
    Run the compiler agent with streaming output.

    Uses streaming so the terminal shows progress tokens as the HTML is
    generated instead of hanging silently. Worker results are truncated to
    _MAX_RESULT_CHARS each before being sent to prevent enormous payloads.

    worker_results may include Exception objects (from asyncio.gather with
    return_exceptions=True) — these are converted to failure records.
    """
    # Normalize exceptions from gather
    normalized: list[dict] = []
    for r in worker_results:
        if isinstance(r, Exception):
            normalized.append({
                "worker": "Unknown",
                "type": "unknown",
                "task": "",
                "result": f"Worker raised exception: {r}",
                "success": False,
            })
        elif isinstance(r, dict):
            normalized.append(r)
        else:
            normalized.append({
                "worker": "Unknown",
                "type": "unknown",
                "task": "",
                "result": str(r),
                "success": True,
            })

    # Truncate each worker result so the compiler payload stays manageable
    for entry in normalized:
        text = entry.get("result", "")
        if len(text) > _MAX_RESULT_CHARS:
            entry["result"] = (
                text[:_MAX_RESULT_CHARS]
                + f"\n\n... [truncated — original length {len(text):,} chars] ..."
            )

    payload = {
        "ticker": ticker,
        "mode": mode,
        "goal": goal,
        "total_workers": len(normalized),
        "successful": sum(1 for r in normalized if r.get("success")),
        "failed": sum(1 for r in normalized if not r.get("success")),
        "worker_results": normalized,
    }

    company_ctx = ""
    if company_info:
        company_ctx = (
            f"\n\n<company_info>\n{company_info}\n</company_info>\n\n"
            "Use the company profile above to understand the business context, "
            "sector, and key ratios. The worker findings below contain the deep "
            "analysis — synthesize both into your report.\n\n"
        )

    user_message = (
        f"Write an HTML investment report for {ticker} ({mode} mode)."
        f"{company_ctx}"
        f"\n\n{json.dumps(payload, indent=2, ensure_ascii=False, default=str)}"
    )

    msgs: list[dict] = [
        {"role": "system", "content": COMPILER_SYSTEM},
        {"role": "user",   "content": user_message},
    ]

    compiler_extra = _claude_extra(THINKING_BUDGETS["compiler"])
    if _logger:
        _logger.llm_request("compiler", MODELS["compiler"], msgs, compiler_extra)

    # Stream the response so the terminal shows live progress
    print("[AIER] Compiler streaming", end="", flush=True)
    chunks: list[str] = []

    stream = await client.chat.completions.create(
        model=MODELS["compiler"],
        messages=msgs,  # type: ignore[arg-type]
        stream=True,
        extra_body=compiler_extra,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            chunks.append(delta)
            # Print a dot every ~500 chars so the user sees progress
            if len("".join(chunks)) % 500 < len(delta):
                print(".", end="", flush=True)

    print()  # newline after dots
    html = "".join(chunks).strip()

    # Strip any accidental markdown fences around the HTML
    if html.startswith("```"):
        lines = html.split("\n")
        html = "\n".join(lines[1:])
        if html.rstrip().endswith("```"):
            html = html.rstrip()[:-3]

    if _logger:
        _logger.info(f"Compiler produced **{len(html):,}** chars of HTML")

    return html


# =============================================================================
# Main entry point
# =============================================================================

async def run_analysis(ticker: str, mode: str, *, request_id: str | None = None) -> str:
    """
    Run the full analysis pipeline for a given ticker and mode.

    Args:
        ticker: Company ticker, e.g. "ANGELONE", "RELIANCE"
        mode:   One of: full_report, risk_analysis, valuation,
                        peer_comparison, buffett_audit
        request_id: Optional request ID for log correlation.

    Returns:
        HTML string of the compiled report.

    Raises:
        ValueError: if the ticker is not found in the DB or the planner
                    returns invalid JSON.
    """
    global _logger, _slog

    ticker = ticker.upper()
    _logger = RunLogger.for_run(ticker, mode, agent_name="agent", request_id=request_id)
    _slog = _get_structured_logger("agent", request_id=request_id or "", ticker=ticker, mode=mode, agent="agent")

    print(f"[AIER] Log → {_logger.path}")
    print(f"[AIER] Starting analysis: {ticker} / {mode}")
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
    print(f"[AIER] Pre-fetch done: {len(documents)} documents available")

    # --- Step 1: Planner ---
    _logger.section("Loop 1 — Planner")
    _slog.info("Planner started", extra={"event": "phase_change", "phase": "planner"})
    print("[AIER] Running planner...")
    plan = await run_planner(ticker, mode, company_info, doc_index)

    workers = plan.get("workers", [])
    goal = plan.get("goal", f"{mode} analysis for {ticker}")
    print(f"[AIER] Plan: {len(workers)} workers — {goal}")
    for i, w in enumerate(workers, 1):
        print(f"  [{i}] {w.get('type', '?')} | {w.get('name', 'unnamed')}")

    # --- Step 2: Workers in parallel ---
    _logger.section("Loop 2 — Workers")
    _slog.info("Workers started", extra={"event": "phase_change", "phase": "workers"})
    print("[AIER] Running workers in parallel...")
    worker_tasks = []
    for spec in workers:
        worker_type = spec.get("type", "")
        if worker_type == "math_complex_reasoning":
            worker_tasks.append(run_math_worker(spec, ticker))
        elif worker_type == "doc_reader":
            worker_tasks.append(run_doc_reader(spec))
        else:
            async def _unknown(s: dict = spec) -> dict:
                return {
                    "worker": s.get("name", "unknown"),
                    "type": s.get("type", "unknown"),
                    "task": s.get("task", ""),
                    "result": f"Unknown worker type: '{s.get('type')}'",
                    "success": False,
                }
            worker_tasks.append(_unknown())

    results = await asyncio.gather(*worker_tasks, return_exceptions=True)

    successful = sum(
        1 for r in results if isinstance(r, dict) and r.get("success")
    )
    _logger.info(f"Workers done: **{successful}/{len(results)}** succeeded")
    print(f"[AIER] Workers done: {successful}/{len(results)} succeeded")

    # --- Step 3: Compiler ---
    _logger.section("Loop 3 — Compiler")
    _slog.info("Compiler started", extra={"event": "phase_change", "phase": "compiler"})
    print("[AIER] Running compiler...")
    html = await run_compiler(goal, list(results), ticker, mode, company_info)
    print(f"[AIER] Report compiled: {len(html):,} chars")

    _logger.done(f"HTML report: **{len(html):,}** chars")
    _slog.info("Pipeline complete", extra={"event": "phase_change", "phase": "done"})
    return html
