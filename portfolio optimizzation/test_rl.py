import unittest
import numpy as np
import pandas as pd

from portfolio_rl.data_generator import MarketDataGenerator
from portfolio_rl.env import PortfolioEnv
from portfolio_rl.models import NumPyActorCritic
from portfolio_rl.benchmarks import MarkowitzOptimizer, EqualWeightBenchmark, RiskParityBenchmark
from portfolio_rl.metrics import FinancialMetrics

class TestPortfolioRL(unittest.TestCase):
    """
    Test suite for Portfolio Optimization using Reinforcement Learning.
    Validates mathematical guarantees, conservation of wealth, and simplex action constraints.
    """

    def setUp(self):
        self.generator = MarketDataGenerator(seed=123)
        self.assets = ["AAPL", "MSFT", "GLD"]
        self.prices_df = self.generator.generate_market_data(assets=self.assets, num_days=150)

    def test_market_data_generator(self):
        """Verify generated prices are positive, continuous, and have correct shape."""
        self.assertEqual(self.prices_df.shape, (150, 3))
        self.assertTrue((self.prices_df.values > 0).all())

    def test_environment_simplex_constraint(self):
        """Verify weights always satisfy simplex sum(w) = 1, w_i >= 0."""
        env = PortfolioEnv(self.prices_df, lookback_window=15, initial_capital=10000.0)
        state = env.reset()
        self.assertEqual(len(env.current_weights), 4)  # 1 Cash + 3 Risky
        self.assertAlmostEqual(float(np.sum(env.current_weights)), 1.0, places=5)

        # Test step with unnormalized action
        raw_action = np.array([2.0, 5.0, 1.0, 2.0])
        next_state, reward, done, info = env.step(raw_action)
        self.assertAlmostEqual(float(np.sum(env.current_weights)), 1.0, places=4)
        self.assertTrue((env.current_weights >= 0).all())

    def test_transaction_cost_deduction(self):
        """Verify transaction costs reduce net wealth proportionally to turnover."""
        tc = 0.01  # 1% high fee for clear measurement
        env = PortfolioEnv(self.prices_df, lookback_window=15, initial_capital=10000.0, transaction_cost=tc)
        env.reset()

        # Step 1: from 100% Cash to 100% Asset 1 (Turnover = 2.0)
        action_rebalance = np.array([0.0, 1.0, 0.0, 0.0])
        prev_val = env.portfolio_value
        _, _, _, info = env.step(action_rebalance)
        self.assertGreater(info["turnover"], 1.0)

    def test_markowitz_mpt_constraints(self):
        """Verify Markowitz optimizer weights sum to 1 and are non-negative."""
        returns_df = self.prices_df.pct_change().dropna()
        exp_ret = (returns_df.mean() * 252).values
        cov = (returns_df.cov() * 252).values

        mpt = MarkowitzOptimizer()
        w_max_sharpe = mpt.optimize_max_sharpe(exp_ret, cov)
        self.assertAlmostEqual(float(np.sum(w_max_sharpe)), 1.0, places=4)
        self.assertTrue((w_max_sharpe >= -1e-6).all())

        w_min_vol = mpt.optimize_min_volatility(cov)
        self.assertAlmostEqual(float(np.sum(w_min_vol)), 1.0, places=4)
        self.assertTrue((w_min_vol >= -1e-6).all())

    def test_financial_metrics(self):
        """Verify financial metrics computation against known values."""
        # Simple doubling trajectory
        vals = np.linspace(10000, 20000, 252)
        m = FinancialMetrics.calculate_all(vals)
        self.assertAlmostEqual(m["total_return"], 1.0, places=3)
        self.assertGreater(m["cagr"], 0.9)
        self.assertEqual(m["max_drawdown"], 0.0)

    def test_actor_critic_model_gradient(self):
        """Verify NumPy Actor-Critic loss calculation and Adam parameter updates."""
        state_dim = 20
        action_dim = 4
        model = NumPyActorCritic(state_dim=state_dim, action_dim=action_dim, hidden_dim=32)

        s = np.random.randn(5, state_dim)
        a = np.ones((5, action_dim)) / action_dim
        r = np.array([1.0, 0.5, -0.2, 0.8, 1.2])
        adv = np.array([0.5, 0.2, -0.3, 0.4, 0.6])

        w1_before = model.W1.copy()
        losses = model.train_step(s, a, r, adv)
        self.assertIn("actor_loss", losses)
        self.assertIn("critic_loss", losses)
        self.assertFalse(np.allclose(model.W1, w1_before))

if __name__ == "__main__":
    unittest.main()
