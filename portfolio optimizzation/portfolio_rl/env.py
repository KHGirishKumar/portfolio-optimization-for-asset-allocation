import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional

class PortfolioEnv:
    """
    Continuous Multi-Asset Portfolio Allocation Environment.
    Adheres to the standard Reinforcement Learning MDP formulation:
    - State: Lookback window of multi-feature asset indicators + previous weights
    - Action: Continuous asset allocation weights on the simplex (Cash + Assets)
    - Dynamics: Price drift, proportional transaction costs & slippage
    - Reward: Configurable (Log Return, Differential Sharpe, Risk-Adjusted, Sortino)
    """

    def __init__(
        self,
        prices_df: pd.DataFrame,
        features_tensor: Optional[np.ndarray] = None,
        lookback_window: int = 30,
        initial_capital: float = 10000.0,
        transaction_cost: float = 0.001,  # 10 bps
        risk_free_rate: float = 0.03,    # 3% annual
        reward_type: str = "differential_sharpe",  # "log_return", "differential_sharpe", "risk_adjusted", "sortino"
        risk_aversion: float = 0.5
    ):
        self.prices_df = prices_df.copy()
        self.asset_names = prices_df.columns.tolist()
        self.num_assets = len(self.asset_names)  # risky assets
        self.num_actions = self.num_assets + 1   # Risky assets + 1 Cash asset

        self.lookback_window = lookback_window
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.risk_free_daily = (1.0 + risk_free_rate) ** (1.0 / 252.0) - 1.0
        self.reward_type = reward_type
        self.risk_aversion = risk_aversion

        # Compute price relatives y_t = P_t / P_{t-1}
        price_values = self.prices_df.values
        self.num_steps = len(price_values)
        self.price_relatives = np.ones((self.num_steps, self.num_actions), dtype=np.float32)
        # Cash price relative = 1 + rf_daily
        self.price_relatives[:, 0] = 1.0 + self.risk_free_daily
        # Risky assets price relatives
        self.price_relatives[1:, 1:] = price_values[1:] / np.maximum(price_values[:-1], 1e-6)

        # Precompute or format features
        if features_tensor is None:
            from .data_generator import MarketDataGenerator
            self.features = MarketDataGenerator.extract_features(prices_df, lookback=lookback_window)
        else:
            self.features = features_tensor

        # Internal state tracking
        self.current_step = 0
        self.portfolio_value = self.initial_capital
        self.current_weights = np.zeros(self.num_actions, dtype=np.float32)
        self.current_weights[0] = 1.0  # 100% Cash initially

        # History tracking
        self.portfolio_history = []
        self.weights_history = []
        self.rewards_history = []

        # For Differential Sharpe Ratio calculation (Moody & Saffell)
        self.eta = 0.05  # exponential decay factor
        self.A_t = 0.0   # running exponential moving average of return
        self.B_t = 0.0   # running exponential moving average of squared return

    def reset(self, start_step: Optional[int] = None) -> np.ndarray:
        """
        Resets environment to starting state.
        """
        if start_step is None:
            self.current_step = self.lookback_window
        else:
            self.current_step = max(self.lookback_window, start_step)

        self.portfolio_value = self.initial_capital
        self.current_weights = np.zeros(self.num_actions, dtype=np.float32)
        self.current_weights[0] = 1.0  # 100% Cash

        self.portfolio_history = [self.portfolio_value]
        self.weights_history = [self.current_weights.copy()]
        self.rewards_history = []

        self.A_t = 0.0
        self.B_t = 1e-4

        return self._get_observation()

    def _get_observation(self) -> np.ndarray:
        """
        Constructs observation vector / matrix:
        Includes historical window features + current portfolio weights.
        """
        # Shape: (lookback_window, num_assets, num_features)
        window_feats = self.features[self.current_step - self.lookback_window : self.current_step]
        # Flattened features
        flat_feats = window_feats.flatten()
        # Concat current portfolio weights
        obs = np.concatenate([flat_feats, self.current_weights], dtype=np.float32)
        return obs

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Executes one step in the environment.
        action: proposed target weights vector [w_cash, w_asset1, ..., w_assetN]
        """
        # 1. Project action to valid simplex (non-negative and sum to 1)
        action = np.maximum(action, 0.0)
        action_sum = np.sum(action)
        if action_sum < 1e-7:
            target_weights = np.zeros(self.num_actions, dtype=np.float32)
            target_weights[0] = 1.0  # Cash
        else:
            target_weights = (action / action_sum).astype(np.float32)

        # 2. Compute turnover and transaction costs
        # Turnover = sum of absolute weight changes between target weights and current weights
        weight_change = np.sum(np.abs(target_weights - self.current_weights))
        cost_multiplier = 1.0 - (self.transaction_cost * weight_change)
        cost_multiplier = max(cost_multiplier, 0.0)

        # 3. Market moves from current_step to current_step + 1
        y_t = self.price_relatives[self.current_step]
        
        # Portfolio rate of return before fees
        gross_return = np.dot(target_weights, y_t)
        net_return = gross_return * cost_multiplier

        # Update portfolio value
        prev_value = self.portfolio_value
        self.portfolio_value = prev_value * net_return

        # 4. Weight drift caused by price changes
        drifted_weights = (target_weights * y_t) / (gross_return + 1e-8)
        self.current_weights = drifted_weights.astype(np.float32)

        # 5. Compute Reward
        step_return = net_return - 1.0
        reward = self._calculate_reward(step_return, weight_change)

        # Record histories
        self.portfolio_history.append(self.portfolio_value)
        self.weights_history.append(self.current_weights.copy())
        self.rewards_history.append(reward)

        # Advance step
        self.current_step += 1
        done = self.current_step >= (self.num_steps - 1) or self.portfolio_value <= (self.initial_capital * 0.1)

        info = {
            "step": self.current_step,
            "portfolio_value": self.portfolio_value,
            "step_return": step_return,
            "gross_return": gross_return - 1.0,
            "turnover": float(weight_change),
            "weights": self.current_weights.tolist()
        }

        obs = self._get_observation() if not done else np.zeros_like(self._get_observation())
        return obs, float(reward), done, info

    def _calculate_reward(self, step_return: float, turnover: float) -> float:
        """
        Calculates step reward based on the selected quantitative objective.
        """
        if self.reward_type == "log_return":
            # Log utility (Kelly criterion)
            return float(np.log(max(1.0 + step_return, 1e-6)))

        elif self.reward_type == "differential_sharpe":
            # Moody & Saffell Differential Sharpe Ratio (D_t)
            # D_t = (B_{t-1} * delta_A_t - 0.5 * A_{t-1} * delta_B_t) / (B_{t-1} - A_{t-1}^2)^(3/2)
            delta_A = step_return - self.A_t
            delta_B = (step_return ** 2) - self.B_t
            variance = self.B_t - (self.A_t ** 2)
            
            if variance > 1e-6:
                diff_sharpe = (self.B_t * delta_A - 0.5 * self.A_t * delta_B) / (variance ** 1.5)
            else:
                diff_sharpe = step_return

            # Update running stats
            self.A_t += self.eta * delta_A
            self.B_t += self.eta * delta_B

            # Scale and clip for RL gradient stability
            return float(np.clip(diff_sharpe, -5.0, 5.0))

        elif self.reward_type == "sortino":
            # Penalizes downside deviations more heavily
            downside = min(0.0, step_return) ** 2
            reward = step_return - 2.5 * downside - (self.transaction_cost * turnover)
            return float(reward * 100.0)

        elif self.reward_type == "risk_adjusted":
            # Mean-variance reward with turnover penalty
            reward = step_return - (self.risk_aversion * (step_return ** 2)) - (self.transaction_cost * turnover)
            return float(reward * 100.0)

        else:
            return float(step_return * 100.0)
