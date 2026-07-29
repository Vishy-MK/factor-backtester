"""Statistical significance testing for backtest results."""

from stats.attribution import (
    RegressionResult,
    correlation_matrix,
    decompose_return,
    factor_regression,
    market_attribution,
    rolling_beta,
)
from stats.bootstrap import (
    BootstrapResult,
    analytic_sharpe_se,
    block_bootstrap,
    sharpe_confidence_interval,
    sharpe_ratio,
)
from stats.permutation import (
    PermutationResult,
    permutation_test,
    random_portfolio_benchmark,
    shuffle_ranks_cross_sectionally,
)

__all__ = [
    "BootstrapResult",
    "PermutationResult",
    "RegressionResult",
    "analytic_sharpe_se",
    "block_bootstrap",
    "correlation_matrix",
    "decompose_return",
    "factor_regression",
    "market_attribution",
    "permutation_test",
    "random_portfolio_benchmark",
    "rolling_beta",
    "sharpe_confidence_interval",
    "sharpe_ratio",
    "shuffle_ranks_cross_sectionally",
]
