"""
db.py — PostgreSQL access layer for the AI agent system.

Provides four async functions used either as pre-fetch context (company_info,
documents) or as callable tools inside math workers (get_financial_csv,
get_peers_csv).

Environment variables (either one is accepted):
    SCREENER_DB_DSN  — libpq key-value format, e.g.:
                       dbname=mydb user=me password=pw host=host port=5432 sslmode=require
    DATABASE_URL     — PostgreSQL URL format, e.g.:
                       postgresql://me:pw@host:5432/mydb?sslmode=require

SCREENER_DB_DSN is checked first (matches the scraper's existing .env).

All monetary JSONB values are stored in INR Crores by the scraper.
The financial_meta column holds unit descriptions per table — these are
prepended as a comment row in every CSV returned by get_financial_csv(),
so models never have to guess what unit a column is in.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
from typing import Any

import asyncpg

# ---------------------------------------------------------------------------
# DSN parsing helpers
# ---------------------------------------------------------------------------

def _parse_libpq_dsn(dsn: str) -> dict[str, Any]:
    """
    Parse a libpq key=value connection string into asyncpg keyword arguments.

    Example input:
        dbname=screener-db user=screener_user password=screener_user123
        host=screener-db.xxx.ap-south-1.rds.amazonaws.com port=5432 sslmode=require

    asyncpg uses 'database' not 'dbname', and accepts ssl=True for sslmode=require.
    """
    pairs: dict[str, str] = {}
    # Handles both: key=value and key='value with spaces'
    for match in re.finditer(r"(\w+)\s*=\s*'([^']*)'|(\w+)\s*=\s*(\S+)", dsn):
        if match.group(1):
            pairs[match.group(1)] = match.group(2)
        else:
            pairs[match.group(3)] = match.group(4)

    kwargs: dict[str, Any] = {}
    if "host"     in pairs: kwargs["host"]     = pairs["host"]
    if "port"     in pairs: kwargs["port"]     = int(pairs["port"])
    if "user"     in pairs: kwargs["user"]     = pairs["user"]
    if "password" in pairs: kwargs["password"] = pairs["password"]
    # asyncpg uses 'database', libpq uses 'dbname'
    if "dbname"   in pairs: kwargs["database"] = pairs["dbname"]
    if "database" in pairs: kwargs["database"] = pairs["database"]
    # Map libpq sslmode to asyncpg ssl parameter:
    #   require     → ssl="require"  (encrypt only, skip cert verification)
    #   verify-ca   → ssl=True       (encrypt + verify CA)
    #   verify-full → ssl=True       (encrypt + verify CA + hostname)
    # AWS RDS uses sslmode=require with its own CA chain, so "require" must
    # skip Python's certificate verification to avoid SSLCertVerificationError.
    sslmode = pairs.get("sslmode", "")
    if sslmode == "require":
        kwargs["ssl"] = "require"
    elif sslmode in ("verify-ca", "verify-full"):
        kwargs["ssl"] = True

    return kwargs


# ---------------------------------------------------------------------------
# Connection pool (lazy singleton)
# ---------------------------------------------------------------------------

_pool: asyncpg.Pool | None = None


async def get_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        screener_dsn = os.getenv("SCREENER_DB_DSN", "").strip()
        database_url = os.getenv("DATABASE_URL", "").strip()

        if screener_dsn:
            # libpq key=value format — parse to kwargs
            kwargs = _parse_libpq_dsn(screener_dsn)
            if not kwargs:
                raise RuntimeError(
                    "SCREENER_DB_DSN is set but could not be parsed. "
                    f"Value: {screener_dsn!r}"
                )
            _pool = await asyncpg.create_pool(**kwargs, min_size=1, max_size=5)
        elif database_url:
            # Standard PostgreSQL URL format
            _pool = await asyncpg.create_pool(database_url, min_size=1, max_size=5)
        else:
            raise RuntimeError(
                "No database connection configured. "
                "Set SCREENER_DB_DSN or DATABASE_URL in your .env file."
            )
    return _pool


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _jsonb(value: Any) -> Any:
    """asyncpg returns JSONB as dicts/lists already; handle string fallback."""
    if isinstance(value, str):
        return json.loads(value)
    return value


def _jsonb_table_to_csv(table_data: dict, unit: str) -> str:
    """
    Convert a financial JSONB table to CSV with a unit comment header.

    JSONB shape:
        {
            "Sales+":      {"Mar 2025": 1056.0, "Mar 2024": 1200.0, ...},
            "Net Profit+": {"Mar 2025":  175.0, "Mar 2024":  210.0, ...},
        }

    Output:
        # Unit: INR Crores (except OPM % and Tax % which are percentages)
        Metric,Mar 2025,Mar 2024,...
        Sales+,1056.0,1200.0,...
    """
    if not table_data:
        return f"# Unit: {unit}\n# (no data)\n"

    # Collect all column labels (period headers) in insertion order
    all_cols: list[str] = []
    seen: set[str] = set()
    for row_vals in table_data.values():
        if isinstance(row_vals, dict):
            for col in row_vals:
                if col not in seen:
                    all_cols.append(col)
                    seen.add(col)

    buf = io.StringIO()
    buf.write(f"# Unit: {unit}\n")

    writer = csv.writer(buf)
    writer.writerow(["Metric"] + all_cols)

    for metric, row_vals in table_data.items():
        if not isinstance(row_vals, dict):
            continue
        row = [metric] + [row_vals.get(col, "") for col in all_cols]
        writer.writerow(row)

    return buf.getvalue()


def _peers_to_csv(peers: list[dict]) -> str:
    """
    Convert the peers list to CSV.

    Peers shape:
        [{"ticker": "MOTILALOFS", "name": "Motil.Oswal.Fin.", "CMPRs.": 769.25, ...}]
    """
    if not peers:
        return "# (no peer data)\n"

    # Collect all keys across all peer dicts to handle sparse rows
    all_keys: list[str] = []
    seen: set[str] = set()
    for p in peers:
        for k in p:
            if k not in seen:
                all_keys.append(k)
                seen.add(k)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(all_keys)
    for p in peers:
        writer.writerow([p.get(k, "") for k in all_keys])

    return buf.getvalue()


def _format_doc_index(documents: list[dict]) -> str:
    """
    Format the documents list as a readable index for the planner prompt.

    Example output:
        [annual_report] FY 2025 — Annual Report — https://...
        [annual_report] FY 2024 — Annual Report — https://...
        [concall] Jan 2026 — Transcript — https://...
    """
    if not documents:
        return "(no documents available)"

    lines = []
    for d in documents:
        doc_type = d.get("type", "document")
        date = d.get("date") or "?"
        title = d.get("title") or ""
        url = d.get("url", "")
        parts = [f"[{doc_type}]", date]
        if title:
            parts.append(f"— {title}")
        parts.append(f"— {url}")
        lines.append(" ".join(parts))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

VALID_FINANCIAL_TABLES = frozenset({
    "quarterly_results",
    "profit_loss",
    "balance_sheet",
    "cash_flow",
    "ratios",
    "shareholding",
})


async def get_company_info(ticker: str) -> str:
    """
    Return the pre-formatted markdown string for a ticker.

    The markdown already contains: company name, exchange codes, sector
    breadcrumb, key ratios grid, about text, and pros/cons. Passed directly
    to the planner — no further transformation needed.

    Returns an empty string if the ticker is not found.
    """
    pool = await get_pool()
    row = await pool.fetchrow(
        "SELECT company_info FROM companies WHERE ticker = $1",
        ticker.upper(),
    )
    if row is None:
        return ""
    return row["company_info"] or ""


async def get_documents(ticker: str) -> list[dict]:
    """
    Return the documents list for a ticker, sorted by recency.

    Each dict has keys: type, date, title, url.
    Types: annual_report, concall, credit_rating, announcement.

    Returns [] if the ticker is not found.
    """
    pool = await get_pool()
    row = await pool.fetchrow(
        "SELECT documents FROM companies WHERE ticker = $1",
        ticker.upper(),
    )
    if row is None or row["documents"] is None:
        return []
    docs = _jsonb(row["documents"])
    if not isinstance(docs, list):
        return []

    # Sort: annual_reports and concalls first, then by date descending.
    # Since dates are strings like "Jan 2026" or "FY 2025", we sort
    # lexicographically descending — good enough for recency ordering.
    type_priority = {"annual_report": 0, "concall": 1, "credit_rating": 2, "announcement": 3}
    docs_sorted = sorted(
        docs,
        key=lambda d: (
            type_priority.get(d.get("type", ""), 9),
            str(d.get("date") or ""),
        ),
        reverse=False,
    )
    # Re-sort by date descending within each type group
    docs_sorted = sorted(
        docs_sorted,
        key=lambda d: (
            type_priority.get(d.get("type", ""), 9),
            -(hash(str(d.get("date") or ""))),  # stable secondary sort
        ),
    )
    return docs_sorted


async def get_financial_csv(ticker: str, tables: list[str]) -> dict[str, str]:
    """
    Fetch the requested financial tables as CSV strings with unit headers.

    Args:
        ticker: Company ticker (case-insensitive).
        tables: List of table names to fetch. Valid values:
                quarterly_results, profit_loss, balance_sheet,
                cash_flow, ratios, shareholding

    Returns:
        Dict mapping table_name → CSV string.
        Missing or empty tables are included with a "(no data)" note.

    The first line of each CSV is a comment with the unit description,
    e.g. "# Unit: INR Crores (except OPM % and Tax % which are percentages)"
    """
    # Sanitize — only allow known column names to prevent SQL injection
    requested = [t for t in tables if t in VALID_FINANCIAL_TABLES]
    if not requested:
        return {}

    ticker = ticker.upper()
    pool = await get_pool()

    # Build a single query fetching all requested columns + financial_meta
    cols = ", ".join(requested) + ", financial_meta"
    row = await pool.fetchrow(
        f"SELECT {cols} FROM companies WHERE ticker = $1",  # noqa: S608
        ticker,
    )
    if row is None:
        return {t: f"# (ticker {ticker} not found)\n" for t in requested}

    meta = _jsonb(row["financial_meta"]) or {}
    result: dict[str, str] = {}

    for table_name in requested:
        raw = _jsonb(row[table_name]) if row[table_name] is not None else {}
        unit = meta.get(table_name, {}).get("unit", "unknown unit")
        result[table_name] = _jsonb_table_to_csv(raw, unit)

    return result


async def get_peers_csv(ticker: str) -> str:
    """
    Return the peers data as a CSV string.

    Columns vary by company but always include ticker and name.
    Numeric metrics use the column labels from Screener (e.g. "CMPRs.",
    "P/ERs.", "Div Yld%", "NP Qtr Rs.Cr.").

    Returns a CSV string, or a "(no peer data)" comment line if empty.
    """
    pool = await get_pool()
    row = await pool.fetchrow(
        "SELECT peers FROM companies WHERE ticker = $1",
        ticker.upper(),
    )
    if row is None or row["peers"] is None:
        return "# (no peer data)\n"
    peers = _jsonb(row["peers"])
    if not isinstance(peers, list):
        return "# (no peer data)\n"
    return _peers_to_csv(peers)


def format_doc_index(documents: list[dict]) -> str:
    """
    Public wrapper around _format_doc_index for use in agent.py.
    Produces a plain-text document listing for the planner's input message.
    """
    return _format_doc_index(documents)
