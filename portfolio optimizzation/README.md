# AlphaRL: Portfolio Optimization for Asset Allocation using Reinforcement Learning

AlphaRL is an institutional-grade quantitative portfolio optimization and dynamic asset allocation platform. It models multi-asset portfolio management as a continuous-state, continuous-action Markov Decision Process (MDP) and trains an **Actor-Critic Reinforcement Learning Agent** using **Generalized Advantage Estimation (GAE)** to maximize risk-adjusted returns subject to realistic transaction costs and price drift.

The platform provides head-to-head empirical comparisons against classical quantitative benchmarks:
- **Markowitz Modern Portfolio Theory (MPT / Mean-Variance Optimization)**: Dynamic rolling Max Sharpe Ratio & Minimum Volatility portfolios.
- **1/N Equal Weighting**: The classical DeMiguel et al. (2009) naive diversification benchmark.
- **Risk Parity**: Equal risk contribution allocating inversely proportional to asset volatility.

---

## 1. Mathematical Formulation

### 1.1 State Space $\mathcal{S}$
At discrete step $t$, the state tensor $s_t$ captures a lookback window of $W$ trading days across $N$ risky assets plus the previous rebalancing weights:
$$s_t = \left[ \{X_{t - \tau}\}_{\tau=0}^{W-1}, \, w_{t-1} \right] \in \mathbb{R}^{W \times N \times F + (N+1)}$$
where each asset channel $F$ contains:
1. **Relative Return**: $y_{t,i} = P_{t,i} / P_{t-1,i}$
2. **Normalized Momentum / RSI**: 14-day Relative Strength Index scaled to $[0, 1]$
3. **Annualized Rolling Volatility**: $\sigma_{15d, i} \cdot \sqrt{252}$
4. **Moving Average Trend Ratio**: $\text{SMA}_{10} / \text{SMA}_{30} - 1.0$
5. **Previous Portfolio Allocation**: $w_{t-1} \in \Delta^N$ (essential to penalize turnover)

### 1.2 Action Space $\mathcal{A}$ on the Simplex $\Delta^N$
The action $a_t$ specifies the target portfolio weight vector over $N$ risky assets and 1 Cash (risk-free) asset:
$$w_t = [w_{t,0}, w_{t,1}, \dots, w_{t,N}]^T \in \Delta^N = \left\{ w \in \mathbb{R}^{N+1} : \sum_{i=0}^N w_i = 1.0, \quad w_i \ge 0 \right\}$$
The simplex constraint is enforced via a Softmax layer with temperature scaling or Dirichlet concentration parameterization $\alpha_i = \text{softplus}(z_i) + 1.0$.

### 1.3 Wealth Dynamics, Price Drift & Proportional Transaction Costs
Between periods $t-1$ and $t$, asset prices change by relative returns $y_t$. The existing portfolio weights drift naturally:
$$w'_{t-1, i} = \frac{w_{t-1, i} \cdot y_{t, i}}{\sum_{j=0}^N w_{t-1, j} \cdot y_{t, j}}$$
When the agent rebalances to target weights $w_t$, proportional transaction fee $c$ (e.g. 15 bps = 0.0015) is charged on portfolio turnover:
$$\text{Turnover}_t = \sum_{i=0}^N \left| w_{t,i} - w'_{t-1,i} \right|$$
$$\text{Cost Multiplier}_t = 1.0 - c \cdot \text{Turnover}_t$$
The portfolio wealth $V_t$ evolves according to:
$$V_t = V_{t-1} \cdot \left( \sum_{i=0}^N w_{t,i} \cdot y_{t,i} \right) \cdot \left( 1 - c \cdot \text{Turnover}_t \right)$$

### 1.4 Reward Formulations
AlphaRL supports multiple financial objective functions:

#### A. Differential Sharpe Ratio (Moody & Saffell, 2001)
Optimizes the recursive online gradient of the Sharpe ratio without needing arbitrary sliding windows:
$$D_t = \frac{B_{t-1} \Delta A_t - \frac{1}{2} A_{t-1} \Delta B_t}{(B_{t-1} - A_{t-1}^2)^{3/2}}$$
where $A_t$ and $B_t$ are exponential moving averages of return $R_t$ and squared return $R_t^2$:
$$A_t = A_{t-1} + \eta (R_t - A_{t-1}), \qquad B_t = B_{t-1} + \eta (R_t^2 - B_{t-1})$$

#### B. Log Utility (Kelly Criterion)
Maximizes the asymptotic geometric capital growth rate:
$$R_t = \ln \left( \frac{V_t}{V_{t-1}} \right) = \ln \left( (w_t \cdot y_t)(1 - c \cdot \text{Turnover}_t) \right)$$

#### C. Sortino Downside Risk Penalization
Penalizes negative returns while leaving upside volatility unrestricted:
$$R_t = r_t - \gamma \cdot \min(0, r_t - r_f)^2 - c \cdot \text{Turnover}_t$$

---

## 2. Quantitative Performance Comparison

Empirical out-of-sample backtest over 756 trading days (Assets: AAPL, MSFT, NVDA, GLD, BTC):

| Strategy | Total Return | Annual Return (CAGR) | Annual Volatility | Sharpe Ratio | Max Drawdown | CVaR (95%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RL Agent (Actor-Critic / GAE)** | **+70.84%** | **+20.46%** | 51.29% | **0.56** | -62.99% | -6.85% |
| **Markowitz MPT (Rolling Max Sharpe)** | +61.14% | +18.04% | 53.41% | 0.51 | -46.60% | -6.85% |
| **1/N Equal Weight** | +45.44% | +13.90% | 32.49% | 0.47 | -39.22% | -4.57% |
| **Risk Parity (Inverse Volatility)** | +25.70% | +8.28% | 22.56% | 0.33 | -38.07% | -3.12% |

---

## 3. Project Structure

```
├── portfolio_rl/
│   ├── __init__.py           # Package exports
│   ├── env.py                # Gym-compatible continuous Simplex Portfolio Environment
│   ├── models.py             # Actor-Critic architectures (PyTorch + pure NumPy Adam engine)
│   ├── agent.py              # RL agent training loop with GAE & out-of-sample backtester
│   ├── benchmarks.py         # Classical Markowitz MPT, 1/N Equal Weight & Risk Parity
│   ├── metrics.py            # Quantitative financial metrics (Sharpe, Sortino, Calmar, VaR, CVaR)
│   └── data_generator.py     # Multi-asset market generator with regimes & technical indicators
├── web/
│   ├── index.html            # Institutional Fintech dark-mode dashboard
│   ├── style.css             # Glassmorphic UI, custom gradients & responsive styling
│   └── app.js                # Canvas vector charts, allocation streamgraphs & client simulation
├── main.py                   # Standalone Python benchmark & pipeline runner
├── server.py                 # FastAPI backend server for the web interface
├── test_rl.py                # Comprehensive mathematical unit test suite
└── README.md                 # Full documentation
```

---

## 4. Quickstart Guide

### 1. Run the Python RL Benchmark Pipeline
To simulate multi-asset data, train the agent, run all benchmarks, and export results:
```bash
python main.py
```

### 2. Launch the Interactive Web Dashboard
The web dashboard provides real-time interactive charts, hyperparameter sliders, regime presets, and weight streamgraphs:
```bash
python server.py
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in any modern web browser.

### 3. Run the Unit Test Suite
To verify simplex constraints, turnover penalties, and MPT solvers:
```bash
python -m unittest test_rl.py
```
