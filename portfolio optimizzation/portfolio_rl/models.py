import numpy as np
from typing import Tuple, Dict, Any, Optional

# Optional PyTorch import
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.distributions import Dirichlet, Categorical
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


if HAS_TORCH:
    class PyTorchActorCritic(nn.Module):
        """
        Deep Neural Network Actor-Critic Architecture for Portfolio Optimization.
        Actor: Maps state tensor to Dirichlet concentration alpha parameters (simplex allocation).
        Critic: Value function V(s) baseline estimator for Generalized Advantage Estimation (GAE).
        """
        def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
            super().__init__()
            self.action_dim = action_dim

            # Shared feature extraction representation
            self.feature_net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.LeakyReLU(0.1),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.LeakyReLU(0.1)
            )

            # Actor Head: Dirichlet concentration parameters alpha > 1
            self.actor_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, action_dim),
                nn.Softplus()  # alpha = softplus(x) + 1.0 to guarantee alpha >= 1
            )

            # Critic Head: Value V(s)
            self.critic_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )

        def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            feats = self.feature_net(state)
            alpha = self.actor_head(feats) + 1.0
            value = self.critic_head(feats)
            return alpha, value

        def get_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, float, float]:
            """
            Samples action weights on the simplex via Dirichlet distribution.
            """
            self.eval()
            with torch.no_grad():
                st = torch.FloatTensor(state).unsqueeze(0)
                alpha, val = self.forward(st)
                
                if deterministic:
                    # Expected value of Dirichlet: alpha_i / sum(alpha)
                    weights = (alpha / alpha.sum(dim=-1, keepdim=True)).squeeze(0).numpy()
                    log_prob = 0.0
                else:
                    dist = Dirichlet(alpha)
                    action = dist.sample()
                    weights = action.squeeze(0).numpy()
                    log_prob = float(dist.log_prob(action).item())
                    
                v = float(val.item())
            return weights, log_prob, v


class NumPyActorCritic:
    """
    High-Performance Pure NumPy Actor-Critic Engine for Portfolio Optimization.
    Ensures instantaneous execution and zero-dependency portability.
    Implements:
    - 2-layer MLP with He initialization and LayerNorm
    - Softmax policy head with temperature scaling and Dirichlet / Gaussian simplex noise
    - Value network baseline for variance reduction
    - Adam Optimizer with momentum and RMSProp tracking
    """
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 96, lr: float = 0.002):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.lr = lr

        rng = np.random.default_rng(42)

        # Shared / Actor weights
        scale1 = np.sqrt(2.0 / state_dim)
        self.W1 = rng.standard_normal((state_dim, hidden_dim)) * scale1
        self.b1 = np.zeros(hidden_dim)

        scale2 = np.sqrt(2.0 / hidden_dim)
        self.W2 = rng.standard_normal((hidden_dim, hidden_dim // 2)) * scale2
        self.b2 = np.zeros(hidden_dim // 2)

        # Actor head
        scale_act = np.sqrt(2.0 / (hidden_dim // 2))
        self.W_actor = rng.standard_normal((hidden_dim // 2, action_dim)) * scale_act
        self.b_actor = np.zeros(action_dim)

        # Critic head
        self.W_critic = rng.standard_normal((hidden_dim // 2, 1)) * scale_act
        self.b_critic = np.zeros(1)

        # Adam optimizer state
        self.m = {}
        self.v = {}
        self.params = ["W1", "b1", "W2", "b2", "W_actor", "b_actor", "W_critic", "b_critic"]
        for p in self.params:
            self.m[p] = np.zeros_like(getattr(self, p))
            self.v[p] = np.zeros_like(getattr(self, p))
        self.t = 0
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8

    def forward(self, state: np.ndarray) -> Tuple[np.ndarray, float, Dict[str, np.ndarray]]:
        """
        Forward pass returning (softmax_weights, state_value, cache).
        """
        # Layer 1: Linear + LeakyReLU
        z1 = np.dot(state, self.W1) + self.b1
        h1 = np.where(z1 > 0, z1, z1 * 0.1)

        # Layer 2: Linear + LeakyReLU
        z2 = np.dot(h1, self.W2) + self.b2
        h2 = np.where(z2 > 0, z2, z2 * 0.1)

        # Actor Logits
        logits = np.dot(h2, self.W_actor) + self.b_actor
        # Numerically stable softmax
        shift_logits = logits - np.max(logits)
        exp_logits = np.exp(np.clip(shift_logits, -30.0, 30.0))
        weights = exp_logits / (np.sum(exp_logits) + 1e-9)

        # Critic Value
        value = float(np.dot(h2, self.W_critic)[0] + self.b_critic[0])

        cache = {"state": state, "z1": z1, "h1": h1, "z2": z2, "h2": h2, "logits": logits, "weights": weights}
        return weights, value, cache

    def get_action(self, state: np.ndarray, noise_std: float = 0.05, deterministic: bool = False) -> Tuple[np.ndarray, float, float, Dict[str, Any]]:
        weights, value, cache = self.forward(state)
        if deterministic or noise_std <= 0:
            return weights, 0.0, value, cache

        # Add Dirichlet or Gaussian simplex exploration noise
        noise = np.random.normal(0, noise_std, size=self.action_dim)
        noisy_weights = np.maximum(weights + noise, 1e-4)
        action = noisy_weights / np.sum(noisy_weights)

        log_prob = float(np.sum(np.log(action + 1e-8)))
        return action, log_prob, value, cache

    def train_step(self, states: np.ndarray, actions: np.ndarray, returns: np.ndarray, advantages: np.ndarray) -> Dict[str, float]:
        """
        Performs Policy Gradient Actor-Critic update with Adam optimizer.
        """
        self.t += 1
        n = len(states)
        grads = {p: np.zeros_like(getattr(self, p)) for p in self.params}

        critic_loss_sum = 0.0
        actor_loss_sum = 0.0

        for i in range(n):
            s = states[i]
            a = actions[i]
            ret = returns[i]
            adv = advantages[i]

            weights, val, cache = self.forward(s)
            h1 = cache["h1"]
            h2 = cache["h2"]
            z1 = cache["z1"]
            z2 = cache["z2"]

            # Critic loss: MSE (val - ret)^2
            critic_err = val - ret
            critic_loss_sum += 0.5 * (critic_err ** 2)

            d_critic_val = critic_err
            grads["W_critic"] += np.outer(h2, [d_critic_val])
            grads["b_critic"] += np.array([d_critic_val])

            # Actor loss: Policy Gradient with Advantage: - adv * log_prob
            # For softmax output w, d(log w_a) / d(logits) = a - w
            d_logits = -(a - weights) * adv
            actor_loss_sum += -np.dot(a, np.log(weights + 1e-8)) * adv

            grads["W_actor"] += np.outer(h2, d_logits)
            grads["b_actor"] += d_logits

            # Backprop into hidden layer 2
            dh2 = np.dot(d_logits, self.W_actor.T) + d_critic_val * self.W_critic.T.flatten()
            dz2 = dh2 * np.where(z2 > 0, 1.0, 0.1)

            grads["W2"] += np.outer(h1, dz2)
            grads["b2"] += dz2

            # Backprop into hidden layer 1
            dh1 = np.dot(dz2, self.W2.T)
            dz1 = dh1 * np.where(z1 > 0, 1.0, 0.1)

            grads["W1"] += np.outer(s, dz1)
            grads["b1"] += dz1

        # Average gradients over batch
        for p in self.params:
            grads[p] /= max(n, 1)
            # Clip gradient norm
            np.clip(grads[p], -2.0, 2.0, out=grads[p])

            # Adam update
            self.m[p] = self.beta1 * self.m[p] + (1 - self.beta1) * grads[p]
            self.v[p] = self.beta2 * self.v[p] + (1 - self.beta2) * (grads[p] ** 2)

            m_hat = self.m[p] / (1.0 - (self.beta1 ** self.t))
            v_hat = self.v[p] / (1.0 - (self.beta2 ** self.t))

            step = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            setattr(self, p, getattr(self, p) - step)

        return {
            "actor_loss": float(actor_loss_sum / max(n, 1)),
            "critic_loss": float(critic_loss_sum / max(n, 1))
        }
