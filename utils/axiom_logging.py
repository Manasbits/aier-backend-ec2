"""
axiom_logging.py — Structured JSON logging with Axiom integration.

Configures Python logging with:
  - JSON formatter (stdout) → visible in `docker compose logs`
  - Axiom handler (HTTP ingest) → visible in Axiom dashboard

Env vars (all optional — without them only stdout logging is active):
  AXIOM_TOKEN    — API token with Ingest permission
  AXIOM_ORG_ID   — Axiom organization ID
  AXIOM_DATASET  — Dataset name (default: aier-logs)
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any


class _JSONFormatter(logging.Formatter):
    """Emit each log record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("request_id", "ticker", "mode", "agent", "phase", "event",
                     "duration_s", "report_file", "worker_name", "status_code"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        if record.exc_info and record.exc_info[1]:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


_configured = False


def setup_logging() -> None:
    """Call once at app startup to wire up handlers."""
    global _configured
    if _configured:
        return
    _configured = True

    root = logging.getLogger("aier")
    root.setLevel(logging.INFO)
    root.propagate = False

    fmt = _JSONFormatter()

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setFormatter(fmt)
    root.addHandler(stdout_handler)

    token = os.getenv("AXIOM_TOKEN", "").strip()
    org_id = os.getenv("AXIOM_ORG_ID", "").strip()
    dataset = os.getenv("AXIOM_DATASET", "aier-logs").strip()

    if token and dataset:
        try:
            from axiom_py import Client as AxiomClient
            from axiom_py.logging import AxiomHandler

            axiom_client = AxiomClient(token=token, org_id=org_id)
            ax_handler = AxiomHandler(client=axiom_client, dataset=dataset)
            ax_handler.setFormatter(fmt)
            root.addHandler(ax_handler)
            root.info("Axiom handler attached", extra={"event": "axiom_init", "dataset": dataset})
        except Exception as exc:
            root.warning("Failed to attach Axiom handler: %s", exc)
    else:
        root.info("Axiom not configured — logging to stdout only",
                   extra={"event": "axiom_skip"})


def get_logger(name: str, **defaults: Any) -> logging.LoggerAdapter:
    """
    Return a LoggerAdapter that injects default fields into every record.

    Usage:
        log = get_logger("agent", request_id="abc123", ticker="ANGELONE")
        log.info("Planner started", extra={"phase": "planner"})
    """
    setup_logging()
    base = logging.getLogger(f"aier.{name}")
    return logging.LoggerAdapter(base, defaults)
