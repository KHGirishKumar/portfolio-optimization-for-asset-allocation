import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

class FinancialMetrics:
    """
    Quantitative performance metrics for portfolio evaluation.
    Conforms to CFA institute and institutional quant trading standards.
    """

    @staticmethod
    def calculate_all(
        portfolio_values: np.ndarray,
        weights_history: Optional[np.ndarray] = None,
        benchmark_values: Optional[np.ndarray] = None,
        risk_free_rate: float = 0.03,  # 3% annual
        periods_per_year: int = 252
    ) -> Dict[str, Any]:
        """
        Computes exhaustive financial performance metrics for a portfolio value trajectory.
        """
        portfolio_values = np.asarray(portfolio_values, dtype=float)
        if len(portfolio_values) < 2:
            return {}

        # Daily returns
        daily_returns = np.diff(portfolio_values) / portfolio_values[:-1]
        daily_returns = np.nan_to_num(daily_returns, nan=0.0)
        n_days = len(daily_returns)
        years = max(n_days / periods_per_year, 1e-4)

        # 1. Total & Annualized Return
        total_return = (portfolio_values[-1] / portfolio_values[0]) - 1.0
        cagr = (portfolio_values[-1] / portfolio_values[0]) ** (1.0 / years) - 1.0

        # 2. Annualized Volatility
        daily_vol = np.std(daily_returns, ddof=1) if len(daily_returns) > 1 else 0.0
        annual_vol = daily_vol * np.sqrt(periods_per_year)

        # 3. Sharpe Ratio
        rf_daily = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
        excess_returns = daily_returns - rf_daily
        sharpe = (np.mean(excess_returns) / (daily_vol + 1e-8)) * np.sqrt(periods_per_year)

        # 4. Sortino Ratio (Downside deviation)
        downside_returns = excess_returns[excess_returns < 0]
        downside_std = np.sqrt(np.mean(downside_returns**2)) if len(downside_returns) > 0 else 1e-8
        sortino = (np.mean(excess_returns) / (downside_std + 1e-8)) * np.sqrt(periods_per_year)

        # 5. Drawdown Series & Maximum Drawdown
        peaks = np.maximum.accumulate(portfolio_values)
        drawdowns = (portfolio_values - peaks) / peaks
        max_drawdown = float(np.min(drawdowns))  # Negative number

        # 6. Calmar Ratio
        calmar = cagr / abs(max_drawdown) if abs(max_drawdown) > 1e-6 else 0.0

        # 7. Value at Risk (VaR 95% & 99%) & CVaR (Expected Shortfall)
        var_95 = float(np.percentile(daily_returns, 5))
        var_99 = float(np.percentile(daily_returns, 1))
        cvar_95_tail = daily_returns[daily_returns <= var_95]
        cvar_95 = float(np.mean(cvar_95_tail)) if len(cvar_95_tail) > 0 else var_95

        # 8. Turnover Rate (if weight trajectory supplied)
        turnover_daily_avg = 0.0
        total_turnover = 0.0
        if weights_history is not None and len(weights_history) > 1:
            # sum of absolute weight changes
            weight_diffs = np.sum(np.abs(np.diff(weights_history, axis=0)), axis=1)
            total_turnover = float(np.sum(weight_diffs))
            turnover_daily_avg = float(np.mean(weight_diffs))

        # 9. Beta and Alpha vs Benchmark (if provided)
        beta = 1.0
        alpha = 0.0
        if benchmark_values is not None and len(benchmark_values) == len(portfolio_values):
            bench_returns = np.diff(benchmark_values) / benchmark_values[:-1]
            cov = np.cov(daily_returns, bench_returns)
            bench_var = cov[1, 1]
            if bench_var > 1e-8:
                beta = float(cov[0, 1] / bench_var)
                bench_cagr = (benchmark_values[-1] / benchmark_values[0]) ** (1.0 / years) - 1.0
                alpha = float(cagr - (risk_free_rate + beta * (bench_cagr - risk_free_rate)))

        return {
            "total_return": float(total_return),
            "cagr": float(cagr),
            "annual_volatility": float(annual_vol),
            "sharpe_ratio": float(sharpe),
            "sortino_ratio": float(sortino),
            "max_drawdown": float(max_drawdown),
            "calmar_ratio": float(calmar),
            "var_95": float(var_95),
            "var_99": float(var_99),
            "cvar_95": float(cvar_95),
            "daily_turnover_avg": float(turnover_daily_avg),
            "total_turnover": float(total_turnover),
            "beta": float(beta),
            "alpha": float(alpha),
            "drawdowns": drawdowns.tolist()
        }
