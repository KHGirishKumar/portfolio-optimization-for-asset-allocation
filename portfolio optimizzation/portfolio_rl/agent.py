import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Callable
from .env import PortfolioEnv
from .models import NumPyActorCritic, HAS_TORCH
from .metrics import FinancialMetrics

class PortfolioRLAgent:
    """
    Reinforcement Learning Portfolio Management Agent.
    Implements Actor-Critic policy optimization with:
    - Simplex weight allocation constraint (Dirichlet / Softmax)
    - Generalized Advantage Estimation (GAE)
    - Transaction-cost-aware policy gradient
    - Out-of-sample backtesting & performance reporting
    """

    def __init__(
        self,
        env: PortfolioEnv,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        learning_rate: float = 0.002,
        hidden_dim: int = 96
    ):
        self.env = env
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.learning_rate = learning_rate

        # Infer state dimension
        dummy_state = self.env.reset()
        self.state_dim = len(dummy_state)
        self.action_dim = self.env.num_actions

        # Initialize network
        self.model = NumPyActorCritic(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            lr=learning_rate
        )

        self.training_history = {
            "episode_rewards": [],
            "portfolio_final_values": [],
            "actor_losses": [],
            "critic_losses": []
        }

    def train(
        self,
        num_episodes: int = 50,
        noise_std_start: float = 0.15,
        noise_std_min: float = 0.01,
        callback: Optional[Callable[[int, Dict[str, float]], None]] = None
    ) -> Dict[str, List[float]]:
        """
        Trains the RL agent over multiple market episodes.
        """
        for ep in range(num_episodes):
            state = self.env.reset()
            done = False
            
            # Linear noise decay
            noise_std = max(noise_std_min, noise_std_start * (1.0 - ep / num_episodes))

            states_buf = []
            actions_buf = []
            rewards_buf = []
            values_buf = []
            dones_buf = []

            total_reward = 0.0

            while not done:
                action, _, value, _ = self.model.get_action(state, noise_std=noise_std)
                next_state, reward, done, info = self.env.step(action)

                states_buf.append(state)
                actions_buf.append(action)
                rewards_buf.append(reward)
                values_buf.append(value)
                dones_buf.append(done)

                total_reward += reward
                state = next_state

            # Compute GAE and Returns
            states_arr = np.array(states_buf)
            actions_arr = np.array(actions_buf)
            rewards_arr = np.array(rewards_buf)
            values_arr = np.array(values_buf)
            dones_arr = np.array(dones_buf)
            n_steps = len(rewards_arr)

            # Generalized Advantage Estimation (GAE)
            advantages = np.zeros(n_steps, dtype=np.float32)
            returns = np.zeros(n_steps, dtype=np.float32)
            last_gae = 0.0
            last_val = 0.0  # Terminal state value

            for t in reversed(range(n_steps)):
                next_val = last_val if t == n_steps - 1 else values_arr[t + 1]
                non_terminal = 1.0 - float(dones_arr[t])
                delta = rewards_arr[t] + self.gamma * next_val * non_terminal - values_arr[t]
                last_gae = delta + self.gamma * self.gae_lambda * non_terminal * last_gae
                advantages[t] = last_gae
                returns[t] = advantages[t] + values_arr[t]

            # Normalize advantages
            adv_std = np.std(advantages)
            if adv_std > 1e-8:
                advantages = (advantages - np.mean(advantages)) / (adv_std + 1e-8)

            # Update Policy & Value Network
            loss_dict = self.model.train_step(states_arr, actions_arr, returns, advantages)

            final_val = self.env.portfolio_value
            self.training_history["episode_rewards"].append(float(total_reward))
            self.training_history["portfolio_final_values"].append(float(final_val))
            self.training_history["actor_losses"].append(float(loss_dict["actor_loss"]))
            self.training_history["critic_losses"].append(float(loss_dict["critic_loss"]))

            if callback:
                callback(ep + 1, {
                    "episode": ep + 1,
                    "reward": float(total_reward),
                    "final_value": float(final_val),
                    "actor_loss": float(loss_dict["actor_loss"]),
                    "critic_loss": float(loss_dict["critic_loss"])
                })

        return self.training_history

    def backtest(self) -> Dict[str, Any]:
        """
        Runs deterministic out-of-sample backtest on the full environment series.
        """
        state = self.env.reset()
        done = False

        while not done:
            action, _, _, _ = self.model.get_action(state, deterministic=True)
            next_state, _, done, _ = self.env.step(action)
            state = next_state

        portfolio_vals = np.array(self.env.portfolio_history)
        weights_arr = np.array(self.env.weights_history)

        metrics = FinancialMetrics.calculate_all(
            portfolio_values=portfolio_vals,
            weights_history=weights_arr,
            risk_free_rate=0.03
        )

        return {
            "portfolio_values": portfolio_vals.tolist(),
            "weights_history": weights_arr.tolist(),
            "metrics": metrics,
            "asset_names": ["Cash"] + self.env.asset_names
        }
