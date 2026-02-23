"""
logger.py — Structured markdown run logger for AIER agent pipelines.

Each analysis run writes a single <TICKER>_<mode>_<timestamp>.md file to
the logs/ directory. The file captures every major event in the pipeline:
LLM requests/responses, tool calls and results, timings, and errors.

Usage in an agent module:
    from utils.logger import RunLogger

    logger = RunLogger.for_run(ticker, mode, agent_name)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

# How much of a value to show in the log before truncating
_MAX_SYSTEM_CHARS  =  800
_MAX_USER_CHARS    = 1_500
_MAX_RESPONSE_CHARS = 4_000
_MAX_TOOL_ARG_CHARS =  800
_MAX_TOOL_RES_CHARS = 2_000


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _trunc(text: str, limit: int, label: str = "chars") -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\n… [truncated — {len(text):,} {label} total]"


def _md_fence(content: str, lang: str = "") -> str:
    return f"```{lang}\n{content}\n```"


class RunLogger:
    """Write a structured markdown log for one analysis run."""

    def __init__(self, log_path: Path, ticker: str, mode: str, agent_name: str,
                 request_id: str | None = None):
        self.path = log_path
        self._ticker = ticker
        self._mode = mode
        self._agent = agent_name
        self._request_id = request_id or ""
        self._start = datetime.now()
        self._buf: list[str] = []
        self._tool_call_count = 0

        self._write_header()

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def for_run(
        cls,
        ticker: str,
        mode: str,
        agent_name: str,
        log_dir: Path | None = None,
        request_id: str | None = None,
    ) -> "RunLogger":
        """
        Create a RunLogger for one analysis run.

        Log file: <log_dir>/<TICKER>_<mode>_<timestamp>_<short_id>_<agent>.md
        log_dir defaults to <repo_root>/logs/
        """
        if log_dir is None:
            log_dir = Path(__file__).resolve().parent.parent / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_id = (request_id or "")[:8]
        if short_id:
            filename = f"{ticker.upper()}_{mode}_{timestamp}_{short_id}_{agent_name}.md"
        else:
            filename = f"{ticker.upper()}_{mode}_{timestamp}_{agent_name}.md"
        return cls(log_dir / filename, ticker, mode, agent_name, request_id)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def section(self, title: str) -> None:
        """Top-level section header (##)."""
        self._emit(f"\n---\n\n## {title}\n\n*{_ts()}*\n")

    def subsection(self, title: str) -> None:
        """Sub-section header (###)."""
        self._emit(f"\n### {title}\n")

    def info(self, msg: str) -> None:
        """Plain timestamped info line."""
        self._emit(f"- `{_ts()}` {msg}")

    def error(self, msg: str) -> None:
        """Error line, highlighted."""
        self._emit(f"\n> ⚠️ **ERROR** `{_ts()}` — {msg}\n")

    def llm_request(
        self,
        stage: str,
        model: str,
        messages: list[dict],
        extra_body: dict | None = None,
    ) -> None:
        """
        Log an LLM request.

        Logs model name, thinking budget (if present), and truncated
        system + last user message.
        """
        thinking_budget = None
        if extra_body:
            t = extra_body.get("thinking", {})
            thinking_budget = t.get("budget_tokens") if isinstance(t, dict) else None

        thinking_note = (
            f" · thinking budget: **{thinking_budget:,} tokens**" if thinking_budget else ""
        )

        self._emit(f"\n#### ➤ LLM Request — `{stage}`")
        self._emit(f"- **Model:** `{model}`{thinking_note}")
        self._emit(f"- **Messages:** {len(messages)}")

        for msg in messages:
            role = msg.get("role", "?")
            content = msg.get("content") or ""
            if role == "system":
                text = _trunc(_flatten_content(content), _MAX_SYSTEM_CHARS)
                self._emit(f"\n**System prompt** ({len(_flatten_content(content)):,} chars):")
                self._emit(_md_fence(text))
            elif role == "user":
                text = _trunc(_flatten_content(content), _MAX_USER_CHARS)
                self._emit(f"\n**User message** ({len(_flatten_content(content)):,} chars):")
                self._emit(_md_fence(text))

    def llm_response(
        self,
        stage: str,
        content: Any,
        had_tool_calls: bool = False,
    ) -> None:
        """Log an LLM response (text content only, thinking blocks noted but not logged)."""
        text    = _flatten_content(content)
        n_think = _count_thinking_chars(content)

        self._emit(f"\n#### ◀ LLM Response — `{stage}`")
        self._emit(f"- **Text chars:** {len(text):,}")
        if n_think:
            self._emit(f"- **Thinking chars:** {n_think:,} (not logged)")
        if had_tool_calls:
            self._emit("- **Action:** tool calls requested")
            return

        self._emit(f"\n**Response** ({len(text):,} chars):")
        self._emit(_md_fence(_trunc(text, _MAX_RESPONSE_CHARS)))

    def tool_call(self, iteration: int, name: str, args: dict) -> None:
        """Log a tool call (name + args)."""
        self._tool_call_count += 1
        args_str = json.dumps(args, ensure_ascii=False, indent=2)
        self._emit(f"\n#### 🔧 Tool Call #{iteration} — `{name}`")
        self._emit(_md_fence(_trunc(args_str, _MAX_TOOL_ARG_CHARS, "chars"), "json"))

    def tool_result(self, name: str, result: str) -> None:
        """Log a tool result."""
        self._emit(f"\n**Tool result** `{name}` ({len(result):,} chars):")
        self._emit(_md_fence(_trunc(result, _MAX_TOOL_RES_CHARS)))

    def done(self, summary: str) -> None:
        """Write a completion footer."""
        elapsed = (datetime.now() - self._start).total_seconds()
        self._emit(
            f"\n---\n\n## ✅ Run Complete\n\n"
            f"- **Finished:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- **Elapsed:** {elapsed:.1f}s\n"
            f"- **Total tool calls:** {self._tool_call_count}\n"
            f"- {summary}\n"
        )
        self._flush()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _write_header(self) -> None:
        rid_row = f"| **Request ID** | `{self._request_id}` |\n" if self._request_id else ""
        header = (
            f"# AIER Run Log — {self._ticker} / {self._mode}\n\n"
            f"| Field | Value |\n"
            f"|-------|-------|\n"
            f"| **Ticker** | `{self._ticker}` |\n"
            f"| **Mode** | `{self._mode}` |\n"
            f"| **Agent** | `{self._agent}` |\n"
            f"{rid_row}"
            f"| **Started** | {self._start.strftime('%Y-%m-%d %H:%M:%S')} |\n"
            f"| **Log file** | `{self.path.name}` |\n"
        )
        self._buf.append(header)
        self._flush()

    def _emit(self, line: str) -> None:
        self._buf.append(line)
        # Flush every 5 lines so the file is always readable mid-run
        if len(self._buf) >= 5:
            self._flush()

    def _flush(self) -> None:
        if not self._buf:
            return
        chunk = "\n".join(self._buf) + "\n"
        self._buf.clear()
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(chunk)
        except OSError:
            pass  # never crash the pipeline due to logging failure


# ------------------------------------------------------------------
# Content helpers (handle Claude thinking block lists)
# ------------------------------------------------------------------

def _flatten_content(content: Any) -> str:
    """Extract plain text from a message content (string or thinking-block list)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                btype = block.get("type", "")
                if btype == "text":
                    parts.append(block.get("text", ""))
                elif btype == "file":
                    fname = block.get("file", {}).get("filename", "?")
                    parts.append(f"[PDF file: {fname}]")
            elif hasattr(block, "type"):
                if getattr(block, "type") == "text":
                    parts.append(getattr(block, "text", ""))
        return "\n".join(parts)
    return str(content)


def _count_thinking_chars(content: Any) -> int:
    """Return total chars in thinking blocks (so they can be noted but not logged)."""
    if not isinstance(content, list):
        return 0
    total = 0
    for block in content:
        if isinstance(block, dict) and block.get("type") == "thinking":
            total += len(block.get("thinking", ""))
        elif hasattr(block, "type") and getattr(block, "type") == "thinking":
            total += len(getattr(block, "thinking", ""))
    return total
