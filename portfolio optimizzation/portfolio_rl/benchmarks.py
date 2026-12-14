import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional

class MarkowitzOptimizer:
    """
    Classical Markowitz Mean-Variance Optimization (MPT).
    Solves for Maximum Sharpe Ratio, Minimum Volatility, and the Efficient Frontier.
    Also provides rolling rebalanced out-of-sample portfolio trajectories.
    """

    def __init__(self, risk_free_rate: float = 0.03):
        self.rf = risk_free_rate

    def optimize_max_sharpe(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        allow_short: bool = False
    ) -> np.ndarray:
        """
        Solves for portfolio weights that maximize the Sharpe Ratio:
        max (w^T mu - Rf) / sqrt(w^T Sigma w)
        """
        n = len(expected_returns)
        if n == 0:
            return np.array([])
        if n == 1:
            return np.array([1.0])

        # Negative Sharpe objective
        def neg_sharpe(w):
            port_ret = np.dot(w, expected_returns)
            port_vol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)) + 1e-8)
            return -(port_ret - self.rf) / port_vol

        # Constraints & bounds
        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
        bounds = tuple((-1.0, 1.0) if allow_short else (0.0, 1.0) for _ in range(n))
        init_guess = np.ones(n) / n

        res = minimize(neg_sharpe, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
        if res.success:
            w = res.x
            # Clean numerical noise
            if not allow_short:
                w = np.maximum(w, 0.0)
            return w / np.sum(w)
        return init_guess

    def optimize_min_volatility(
        self,
        cov_matrix: np.ndarray,
        allow_short: bool = False
    ) -> np.ndarray:
        """
        Global Minimum Variance Portfolio:
        min w^T Sigma w  s.t. sum(w) = 1, w >= 0
        """
        n = cov_matrix.shape[0]
        def port_vol(w):
            return np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)) + 1e-8)

        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
        bounds = tuple((-1.0, 1.0) if allow_short else (0.0, 1.0) for _ in range(n))
        init_guess = np.ones(n) / n

        res = minimize(port_vol, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
        if res.success:
            w = res.x
            if not allow_short:
                w = np.maximum(w, 0.0)
            return w / np.sum(w)
        return init_guess

    def compute_efficient_frontier(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        points: int = 35
    ) -> List[Dict[str, float]]:
        """
        Computes the Efficient Frontier curve (Volatility vs Expected Return).
        """
        n = len(expected_returns)
        min_w = self.optimize_min_volatility(cov_matrix)
        min_ret = float(np.dot(min_w, expected_returns))
        max_ret = float(np.max(expected_returns))

        target_returns = np.linspace(min_ret, max_ret * 1.05, points)
        frontier = []

        for target in target_returns:
            def port_vol(w):
                return float(np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)) + 1e-8))

            constraints = (
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
                {'type': 'eq', 'fun': lambda w, trg=target: np.dot(w, expected_returns) - trg}
            )
            bounds = tuple((0.0, 1.0) for _ in range(n))
            init_guess = np.ones(n) / n

            res = minimize(port_vol, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
            if res.success:
                vol = float(port_vol(res.x))
                ret = float(np.dot(res.x, expected_returns))
                frontier.append({
                    "volatility": vol,
                    "return": ret,
                    "sharpe": (ret - self.rf) / (vol + 1e-8)
                })

        return frontier

    def backtest_rolling(
        self,
        prices_df: pd.DataFrame,
        window: int = 60,
        rebalance_days: int = 5,
        transaction_cost: float = 0.001
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Out-of-sample backtest of rolling Markowitz Max Sharpe allocation.
        Includes realistic transaction costs and price drift.
        """
        returns_df = prices_df.pct_change().dropna()
        n_days, n_assets = returns_df.shape

        portfolio_values = np.zeros(n_days - window + 1)
        portfolio_values[0] = 10000.0  # Base capital
        weights_hist = []

        curr_weights = np.ones(n_assets) / n_assets
        rebalance_counter = 0

        for idx, t in enumerate(range(window, n_days)):
            # Check rebalance
            if rebalance_counter % rebalance_days == 0:
                hist_ret = returns_df.iloc[t - window:t]
                exp_ret = (hist_ret.mean() * 252).values
                cov = (hist_ret.cov() * 252).values
                
                new_weights = self.optimize_max_sharpe(exp_ret, cov)
                # Compute turnover cost
                turnover = np.sum(np.abs(new_weights - curr_weights))
                cost = portfolio_values[idx] * turnover * transaction_cost
                portfolio_values[idx] -= cost
                curr_weights = new_weights

            weights_hist.append(curr_weights.copy())
            rebalance_counter += 1

            # Daily asset return
            daily_asset_ret = returns_df.iloc[t].values
            port_ret = np.dot(curr_weights, daily_asset_ret)

            portfolio_values[idx + 1] = portfolio_values[idx] * (1.0 + port_ret)

            # Price drift in weights
            end_val = curr_weights * (1.0 + daily_asset_ret)
            curr_weights = end_val / np.sum(end_val)

        weights_hist.append(curr_weights.copy())
        return portfolio_values, np.array(weights_hist)


class EqualWeightBenchmark:
    """
    1/N Naive Diversification Benchmark.
    Rebalances equally across all risky assets at specified frequency.
    """

    @staticmethod
    def backtest(
        prices_df: pd.DataFrame,
        rebalance_days: int = 21,
        transaction_cost: float = 0.001,
        start_idx: int = 0
    ) -> Tuple[np.ndarray, np.ndarray]:
        returns_df = prices_df.pct_change().dropna().iloc[start_idx:]
        n_days, n_assets = returns_df.shape

        portfolio_values = np.zeros(n_days + 1)
        portfolio_values[0] = 10000.0
        weights_hist = []

        target_weights = np.ones(n_assets) / n_assets
        curr_weights = target_weights.copy()

        for t in range(n_days):
            if t % rebalance_days == 0:
                turnover = np.sum(np.abs(target_weights - curr_weights))
                portfolio_values[t] -= portfolio_values[t] * turnover * transaction_cost
                curr_weights = target_weights.copy()

            weights_hist.append(curr_weights.copy())
            daily_ret = returns_df.iloc[t].values
            port_ret = np.dot(curr_weights, daily_ret)
            portfolio_values[t + 1] = portfolio_values[t] * (1.0 + port_ret)

            end_val = curr_weights * (1.0 + daily_ret)
            curr_weights = end_val / np.sum(end_val)

        weights_hist.append(curr_weights.copy())
        return portfolio_values, np.array(weights_hist)


class RiskParityBenchmark:
    """
    Inverse Volatility / Equal Risk Contribution Benchmark.
    Weights each asset inversely proportional to its rolling standard deviation.
    """

    @staticmethod
    def backtest(
        prices_df: pd.DataFrame,
        window: int = 60,
        rebalance_days: int = 10,
        transaction_cost: float = 0.001
    ) -> Tuple[np.ndarray, np.ndarray]:
        returns_df = prices_df.pct_change().dropna()
        n_days, n_assets = returns_df.shape

        portfolio_values = np.zeros(n_days - window + 1)
        portfolio_values[0] = 10000.0
        weights_hist = []

        curr_weights = np.ones(n_assets) / n_assets

        for idx, t in enumerate(range(window, n_days)):
            if idx % rebalance_days == 0:
                hist_ret = returns_df.iloc[t - window:t]
                vols = hist_ret.std().values + 1e-6
                inv_vols = 1.0 / vols
                target_weights = inv_vols / np.sum(inv_vols)

                turnover = np.sum(np.abs(target_weights - curr_weights))
                portfolio_values[idx] -= portfolio_values[idx] * turnover * transaction_cost
                curr_weights = target_weights.copy()

            weights_hist.append(curr_weights.copy())
            daily_ret = returns_df.iloc[t].values
            port_ret = np.dot(curr_weights, daily_ret)
            portfolio_values[idx + 1] = portfolio_values[idx] * (1.0 + port_ret)

            end_val = curr_weights * (1.0 + daily_ret)
            curr_weights = end_val / np.sum(end_val)

        weights_hist.append(curr_weights.copy())
        return portfolio_values, np.array(weights_hist)
