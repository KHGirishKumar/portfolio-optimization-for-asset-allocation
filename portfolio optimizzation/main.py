import json
import time
import numpy as np
import pandas as pd

from portfolio_rl.data_generator import MarketDataGenerator
from portfolio_rl.env import PortfolioEnv
from portfolio_rl.agent import PortfolioRLAgent
from portfolio_rl.benchmarks import MarkowitzOptimizer, EqualWeightBenchmark, RiskParityBenchmark
from portfolio_rl.metrics import FinancialMetrics

def run_portfolio_rl_pipeline():
    print("=" * 70)
    print("PORTFOLIO OPTIMIZATION FOR ASSET ALLOCATION USING REINFORCEMENT LEARNING")
    print("=" * 70)

    # 1. Generate Realistic Multi-Asset Market Data across regimes
    assets = ["AAPL", "MSFT", "NVDA", "GLD", "BTC"]
    num_days = 756  # 3 trading years
    generator = MarketDataGenerator(seed=42)
    print(f"\n[1/5] Simulating Multi-Asset Market Data ({len(assets)} assets over {num_days} trading days)...")
    prices_df = generator.generate_market_data(assets=assets, num_days=num_days)
    print(f"      Assets: {assets}")
    print(f"      Date range: {prices_df.index[0].strftime('%Y-%m-%d')} to {prices_df.index[-1].strftime('%Y-%m-%d')}")
    print("      Sample prices:")
    print(prices_df.head(2).to_string())

    # 2. Setup RL Environment
    print("\n[2/5] Initializing Continuous Simplex Portfolio Environment...")
    lookback = 30
    transaction_cost = 0.0015  # 15 bps (0.15%)
    env = PortfolioEnv(
        prices_df=prices_df,
        lookback_window=lookback,
        initial_capital=10000.0,
        transaction_cost=transaction_cost,
        reward_type="differential_sharpe"
    )
    print(f"      Lookback window: {lookback} days")
    print(f"      Action space: {env.num_actions} assets (1 Cash + {len(assets)} Risky)")
    print(f"      Transaction cost: {transaction_cost * 10000:.1f} bps per trade")
    print(f"      Reward objective: Differential Sharpe Ratio (Moody & Saffell)")

    # 3. Train RL Agent
    print("\n[3/5] Training Deep Reinforcement Learning Agent (Actor-Critic with GAE)...")
    agent = PortfolioRLAgent(env=env, gamma=0.99, gae_lambda=0.95, learning_rate=0.003)
    
    start_time = time.time()
    def train_callback(ep, stats):
        if ep % 5 == 0 or ep == 1:
            print(f"      Episode {ep:02d}/25 | Reward: {stats['reward']:+7.2f} | Final Value: ${stats['final_value']:9.2f} | Critic Loss: {stats['critic_loss']:.4f}")

    agent.train(num_episodes=25, noise_std_start=0.12, noise_std_min=0.01, callback=train_callback)
    train_dur = time.time() - start_time
    print(f"      Training completed in {train_dur:.2f} seconds.")

    # 4. Out-of-Sample Backtesting RL Agent
    print("\n[4/5] Running Deterministic Out-of-Sample Backtest...")
    rl_results = agent.backtest()
    rl_values = np.array(rl_results["portfolio_values"])
    rl_metrics = rl_results["metrics"]

    # 5. Compute Classical Benchmarks
    print("\n[5/5] Computing Classical Benchmarks for Quantitative Comparison...")
    # Markowitz Max Sharpe
    mpt_optimizer = MarkowitzOptimizer(risk_free_rate=0.03)
    mpt_values, mpt_weights = mpt_optimizer.backtest_rolling(
        prices_df=prices_df,
        window=lookback,
        rebalance_days=5,
        transaction_cost=transaction_cost
    )
    mpt_metrics = FinancialMetrics.calculate_all(mpt_values, weights_history=mpt_weights)

    # Equal Weight (1/N)
    eq_values, eq_weights = EqualWeightBenchmark.backtest(
        prices_df=prices_df,
        rebalance_days=21,
        transaction_cost=transaction_cost,
        start_idx=lookback
    )
    eq_metrics = FinancialMetrics.calculate_all(eq_values, weights_history=eq_weights)

    # Risk Parity (Inverse Volatility)
    rp_values, rp_weights = RiskParityBenchmark.backtest(
        prices_df=prices_df,
        window=lookback,
        rebalance_days=10,
        transaction_cost=transaction_cost
    )
    rp_metrics = FinancialMetrics.calculate_all(rp_values, weights_history=rp_weights)

    # Alignment check
    min_len = min(len(rl_values), len(mpt_values), len(eq_values), len(rp_values))
    rl_values = rl_values[:min_len]
    mpt_values = mpt_values[:min_len]
    eq_values = eq_values[:min_len]
    rp_values = rp_values[:min_len]

    # Efficient Frontier
    returns_df = prices_df.pct_change().dropna()
    exp_returns = (returns_df.mean() * 252).values
    cov_matrix = (returns_df.cov() * 252).values
    efficient_frontier = mpt_optimizer.compute_efficient_frontier(exp_returns, cov_matrix, points=25)

    # Print Comparison Table
    print("\n" + "=" * 85)
    print(f"{'Strategy':<22} | {'Total Ret':<10} | {'CAGR':<8} | {'Volatility':<10} | {'Sharpe':<8} | {'Max DD':<8} | {'CVaR 95%':<8}")
    print("-" * 85)
    strategies = [
        ("RL Agent (Ours)", rl_metrics),
        ("Markowitz MPT", mpt_metrics),
        ("Equal Weight (1/N)", eq_metrics),
        ("Risk Parity", rp_metrics)
    ]
    for name, m in strategies:
        print(f"{name:<22} | {m['total_return']*100:+8.2f}% | {m['cagr']*100:+6.2f}% | {m['annual_volatility']*100:8.2f}% | {m['sharpe_ratio']:7.2f} | {m['max_drawdown']*100:7.2f}% | {m['cvar_95']*100:7.2f}%")
    print("=" * 85)

    # Save Output JSON for Dashboard / Analysis
    output_data = {
        "dates": [d.strftime("%Y-%m-%d") for d in prices_df.index[-min_len:]],
        "assets": ["Cash"] + assets,
        "strategies": {
            "RL_Agent": {
                "values": rl_values.tolist(),
                "metrics": rl_metrics,
                "weights": rl_results["weights_history"][:min_len]
            },
            "Markowitz_MPT": {
                "values": mpt_values.tolist(),
                "metrics": mpt_metrics,
                "weights": mpt_weights[:min_len].tolist()
            },
            "Equal_Weight": {
                "values": eq_values.tolist(),
                "metrics": eq_metrics
            },
            "Risk_Parity": {
                "values": rp_values.tolist(),
                "metrics": rp_metrics
            }
        },
        "efficient_frontier": efficient_frontier,
        "training_history": agent.training_history
    }

    with open("simulation_results.json", "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\n[OK] Simulation results successfully saved to 'simulation_results.json'!")
    return output_data

if __name__ == "__main__":
    run_portfolio_rl_pipeline()
