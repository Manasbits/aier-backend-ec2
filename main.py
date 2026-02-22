"""
main.py — Interactive CLI entry point for AIER.

Repo root = this directory. Dynamically loads agents.<name> and calls run_analysis().
Swap pipelines with --agent:

    python main.py                # uses agents/agent.py (default)
    python main.py --agent agent1

The loaded module must export:
    async def run_analysis(ticker: str, mode: str) -> str: ...
"""

from __future__ import annotations

import asyncio
import importlib
import sys
from datetime import datetime
from pathlib import Path

# Repo root = directory containing main.py
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ---------------------------------------------------------------------------
# Mode registry — shared across all agent implementations
# ---------------------------------------------------------------------------

VALID_MODES = [
    "full_report",
    "risk_analysis",
    "valuation",
    "peer_comparison",
    "buffett_audit",
]

MODE_DESCRIPTIONS = {
    "full_report":     "Comprehensive research — financials, docs, valuation, risks",
    "risk_analysis":   "Risk-focused — debt, earnings quality, promoter behavior",
    "valuation":       "Valuation deep-dive — historical multiples, DCF, peer multiples",
    "peer_comparison": "Peer benchmarking — rank vs sector on key metrics",
    "buffett_audit":   "10-year management audit — promises vs delivery, moat, capital allocation",
}


# ---------------------------------------------------------------------------
# Interactive prompts
# ---------------------------------------------------------------------------

def _prompt_ticker() -> str:
    print()
    ticker = input("  Enter stock ticker (e.g. ANGELONE, RELIANCE): ").strip().upper()
    if not ticker:
        print("  Ticker cannot be empty.")
        return _prompt_ticker()
    return ticker


def _prompt_mode() -> str:
    print()
    print("  Select analysis mode:")
    for i, mode in enumerate(VALID_MODES, 1):
        print(f"    [{i}] {mode:<20}  {MODE_DESCRIPTIONS[mode]}")
    print()
    choice = input("  Enter number or mode name [default: 1]: ").strip()
    if not choice:
        return VALID_MODES[0]
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(VALID_MODES):
            return VALID_MODES[idx]
        print(f"  Invalid choice. Enter 1–{len(VALID_MODES)}.")
        return _prompt_mode()
    if choice in VALID_MODES:
        return choice
    print(f"  Unknown mode '{choice}'. Valid modes: {', '.join(VALID_MODES)}")
    return _prompt_mode()


# ---------------------------------------------------------------------------
# Dynamic agent loader
# ---------------------------------------------------------------------------

def load_agent(agent_name: str):
    """
    Import agents.<agent_name> and return its run_analysis coroutine function.

    Raises SystemExit with a clear message if the module or function is missing.
    """
    module_path = f"agents.{agent_name}"
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError:
        agents_dir = _ROOT / "agents"
        candidates = sorted(
            p.stem for p in agents_dir.glob("agent*.py")
            if p.stem != "__init__"
        )
        print(f"\n  ERROR: Cannot find module '{module_path}'.")
        print(f"  Available agent files: {', '.join(candidates) or '(none found)'}")
        sys.exit(1)

    run_analysis = getattr(module, "run_analysis", None)
    if run_analysis is None or not asyncio.iscoroutinefunction(run_analysis):
        print(
            f"\n  ERROR: '{module_path}' does not export an async "
            f"'run_analysis(ticker, mode)' function."
        )
        sys.exit(1)

    return run_analysis


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="AIER — AI Investment Research Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python backend/main.py\n"
            "  python backend/main.py --agent agent1\n\n"
            "The --agent module must live in agents/ and export:\n"
            "  async def run_analysis(ticker: str, mode: str) -> str: ..."
        ),
    )
    parser.add_argument(
        "--agent",
        default="agent",
        metavar="MODULE",
        help="Agent module name inside backend/ (default: agent)",
    )
    args = parser.parse_args()

    run_analysis = load_agent(args.agent)

    print()
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║   AIER — AI Investment Research Engine       ║")
    print(f"  ║   Pipeline: agents/{args.agent:<30}║")
    print("  ╚══════════════════════════════════════════════╝")

    ticker = _prompt_ticker()
    mode   = _prompt_mode()

    # Output: <repo_root>/output/<TICKER>_<mode>_<timestamp>.html
    output_dir = _ROOT / "output"
    output_dir.mkdir(exist_ok=True)
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M")
    output_path = output_dir / f"{ticker}_{mode}_{timestamp}.html"

    print()
    print(f"  Ticker   : {ticker}")
    print(f"  Mode     : {mode}  —  {MODE_DESCRIPTIONS[mode]}")
    print(f"  Pipeline : agents/{args.agent}.py")
    print(f"  Output   : {output_path}")
    print()

    async def main() -> None:
        html = await run_analysis(ticker, mode)
        output_path.write_text(html, encoding="utf-8")
        print()
        print(f"  Report saved → {output_path}")
        print()

    asyncio.run(main())
