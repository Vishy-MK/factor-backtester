"""Run the full study end to end and write the report.

    python scripts/run_pipeline.py                    # full run
    python scripts/run_pipeline.py --quick            # fewer resamples, for a smoke test
    python scripts/run_pipeline.py --no-permutation   # skip the slow null
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import REPORTS_DIR, BacktestConfig  # noqa: E402
from pipeline import cross_sleeve_regression, run_research  # noqa: E402
from reporting.report import write_report, write_summary_json  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="small resample counts")
    parser.add_argument("--no-permutation", action="store_true")
    parser.add_argument("--no-bootstrap", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="re-download raw data")
    parser.add_argument("--start", default=None)
    parser.add_argument("--permutations", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=None)
    parser.add_argument("--weighting", choices=["equal", "inverse_vol"], default=None)
    parser.add_argument("--rebalance", default=None, help="pandas offset alias, e.g. ME or QE")
    parser.add_argument(
        "--value-prehistory",
        choices=["backfill_earliest", "nan"],
        default=None,
        help="'nan' runs value only on genuinely-known filings (shorter, clean sample)",
    )
    parser.add_argument(
        "--sector-neutral",
        action="store_true",
        help="demean each factor within GICS sector before ranking",
    )
    parser.add_argument("--out", default=None, help="output directory")
    parser.add_argument("--config", default=None, help="JSON config file to load")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)-22s | %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("pipeline")

    if args.config:
        cfg = BacktestConfig.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
    else:
        cfg = BacktestConfig()

    if args.start:
        cfg.data.start = args.start
    if args.weighting:
        cfg.portfolio.weighting = args.weighting
    if args.rebalance:
        cfg.portfolio.rebalance_freq = args.rebalance
    if args.value_prehistory:
        cfg.data.value_prehistory = args.value_prehistory
    if args.sector_neutral:
        cfg.factors.sector_neutral = True
    if args.quick:
        cfg.stats.n_bootstrap = 500
        cfg.stats.n_permutations = 50
    if args.permutations is not None:
        cfg.stats.n_permutations = args.permutations
    if args.bootstrap is not None:
        cfg.stats.n_bootstrap = args.bootstrap

    out_dir = Path(args.out) if args.out else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    report = run_research(
        cfg,
        run_permutation=not args.no_permutation,
        run_bootstrap=not args.no_bootstrap,
        refresh=args.refresh,
    )

    html_path = write_report(report, out_dir / "report.html")
    json_path = write_summary_json(report, out_dir / "summary.json")
    cfg.to_json(out_dir / "config.json")

    blend = cross_sleeve_regression(report)
    if not blend.empty:
        blend.to_csv(out_dir / "blend_regression.csv")

    elapsed = time.time() - started
    log.info("wrote %s", html_path)
    log.info("wrote %s", json_path)

    print("\n" + "=" * 78)
    print(f"{'SLEEVE':<16}{'NET SR':>9}{'GROSS SR':>10}{'ANN RET':>10}{'MAX DD':>9}{'PERM p':>9}")
    print("-" * 78)
    for name, sleeve in report.sleeves.items():
        gross = sleeve.gross_returns
        gross_sr = gross.mean() / gross.std(ddof=1) * (252**0.5)
        perm = f"{sleeve.permutation.p_value:.3f}" if sleeve.permutation else "  -  "
        marker = " *" if name == report.headline else ""
        print(
            f"{name + marker:<16}{sleeve.metrics['sharpe']:>9.2f}{gross_sr:>10.2f}"
            f"{sleeve.metrics['annualised_return']:>9.1%}{sleeve.metrics['max_drawdown']:>9.1%}"
            f"{perm:>9}"
        )
    bench = report.benchmark_metrics
    print("-" * 78)
    print(
        f"{'benchmark':<16}{bench['sharpe']:>9.2f}{bench['sharpe']:>10.2f}"
        f"{bench['annualised_return']:>9.1%}{bench['max_drawdown']:>9.1%}{'  -  ':>9}"
    )
    print("=" * 78)
    print(f"completed in {elapsed / 60:.1f} min  ->  {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
