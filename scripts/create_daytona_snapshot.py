"""
One-time setup: create a Daytona snapshot with Python 3.12, pandas, and numpy.

Run from repo root:
  python scripts/create_daytona_snapshot.py

Requires:
  - DAYTONA_API_KEY in .env (or environment)
  - daytona package installed (pip install daytona)

After this runs successfully, set in .env:
  DAYTONA_SNAPSHOT_ID=aier-python   (optional; this is the default in agent.py)

Then the agent will create sandboxes from this snapshot when running math workers,
so pandas and numpy are available in run_python_sandbox.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Repo root (parent of scripts/)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

SNAPSHOT_NAME = os.getenv("DAYTONA_SNAPSHOT_ID", "aier-python")


def main() -> None:
    api_key = os.getenv("DAYTONA_API_KEY")
    if not api_key:
        print("ERROR: DAYTONA_API_KEY not set. Add it to .env or export it.")
        sys.exit(1)

    try:
        from daytona import Daytona, DaytonaConfig, CreateSnapshotParams, Image
    except ImportError as e:
        print(f"ERROR: Daytona SDK not installed: {e}")
        print("  pip install daytona")
        sys.exit(1)

    print(f"Creating Daytona snapshot: {SNAPSHOT_NAME}")
    print("  Image: Python 3.12 (debian-slim) + pip install numpy pandas")
    print("  This may take a few minutes...")
    print()

    config = DaytonaConfig(api_key=api_key)
    daytona = Daytona(config)

    image = Image.debian_slim("3.12").pip_install("numpy", "pandas")
    params = CreateSnapshotParams(name=SNAPSHOT_NAME, image=image)

    def on_log(s: str) -> None:
        print(s, end="", flush=True)

    try:
        snapshot = daytona.snapshot.create(params, on_logs=on_log)
        print()
        print(f"Snapshot created: {snapshot.name} (id: {snapshot.id})")
        print()
        print("Next steps:")
        print("  1. In .env you can set (optional): DAYTONA_SNAPSHOT_ID=aier-python")
        print("  2. Run the agent: python backend/main.py")
        print("  Math workers will use this snapshot and have pandas/numpy available.")
    except Exception as e:
        print()
        print(f"ERROR: Snapshot creation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
