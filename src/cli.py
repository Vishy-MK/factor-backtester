"""Console-script entry point (``factor-backtest`` after ``pip install -e .``).

A thin wrapper so the installed command and ``python scripts/run_pipeline.py``
execute identical code rather than drifting apart.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    from run_pipeline import main as run  # noqa: PLC0415

    return run()


if __name__ == "__main__":
    raise SystemExit(main())
