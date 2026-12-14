import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional

from portfolio_rl.data_generator import MarketDataGenerator
from portfolio_rl.env import PortfolioEnv
from portfolio_rl.agent import PortfolioRLAgent
from portfolio_rl.benchmarks import MarkowitzOptimizer, EqualWeightBenchmark, RiskParityBenchmark
from portfolio_rl.metrics import FinancialMetrics

app = FastAPI(title="Portfolio Optimization RL API", version="1.0.0")

# Request schema for on-the-fly backtest & training
class SimulationRequest(BaseModel):
    assets: Optional[List[str]] = ["AAPL", "MSFT", "NVDA", "GLD", "BTC"]
    num_days: Optional[int] = 504
    lookback_window: Optional[int] = 30
    transaction_cost_bps: Optional[float] = 15.0  # 15 bps = 0.0015
    reward_type: Optional[str] = "differential_sharpe"
    episodes: Optional[int] = 15
    learning_rate: Optional[float] = 0.003
    risk_free_rate: Optional[float] = 0.03

# Path to static web files
WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

@app.get("/")
def get_index():
    index_file = os.path.join(WEB_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "Web directory ready."}

@app.get("/style.css")
def get_css():
    return FileResponse(os.path.join(WEB_DIR, "style.css"), media_type="text/css")

@app.get("/app.js")
def get_js():
    return FileResponse(os.path.join(WEB_DIR, "app.js"), media_type="application/javascript")

@app.get("/api/initial-data")
def get_initial_data():
    """Returns precomputed simulation results if available, else generates quickly."""
    cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "simulation_results.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            data = json.load(f)
            return JSONResponse(content=data)
    
    # Fallback to quick run
    req = SimulationRequest()
    return run_simulation(req)

@app.post("/api/simulate")
def run_simulation(req: SimulationRequest):
    """Executes a new RL training & benchmark comparison run with user parameters."""
    try:
        generator = MarketDataGenerator(seed=int(req.num_days or 42))
        prices_df = generator.generate_market_data(assets=req.assets, num_days=req.num_days)

        tc = req.transaction_cost_bps / 10000.0  # Convert bps to float

        # Init environment
        env = PortfolioEnv(
            prices_df=prices_df,
            lookback_window=req.lookback_window,
            initial_capital=10000.0,
            transaction_cost=tc,
            reward_type=req.reward_type,
            risk_free_rate=req.risk_free_rate
        )

        # Train agent
        agent = PortfolioRLAgent(
            env=env,
            gamma=0.99,
            gae_lambda=0.95,
            learning_rate=req.learning_rate
        )
        agent.train(num_episodes=req.episodes, noise_std_start=0.12, noise_std_min=0.01)

        # Backtest RL
        rl_results = agent.backtest()
        rl_values = rl_results["portfolio_values"]

        # Classical Benchmarks
        mpt_optimizer = MarkowitzOptimizer(risk_free_rate=req.risk_free_rate)
        mpt_values, mpt_weights = mpt_optimizer.backtest_rolling(
            prices_df=prices_df,
            window=req.lookback_window,
            rebalance_days=5,
            transaction_cost=tc
        )
        mpt_metrics = FinancialMetrics.calculate_all(mpt_values, weights_history=mpt_weights, risk_free_rate=req.risk_free_rate)

        eq_values, eq_weights = EqualWeightBenchmark.backtest(
            prices_df=prices_df,
            rebalance_days=21,
            transaction_cost=tc,
            start_idx=req.lookback_window
        )
        eq_metrics = FinancialMetrics.calculate_all(eq_values, weights_history=eq_weights, risk_free_rate=req.risk_free_rate)

        rp_values, rp_weights = RiskParityBenchmark.backtest(
            prices_df=prices_df,
            window=req.lookback_window,
            rebalance_days=10,
            transaction_cost=tc
        )
        rp_metrics = FinancialMetrics.calculate_all(rp_values, weights_history=rp_weights, risk_free_rate=req.risk_free_rate)

        # Efficient Frontier
        returns_df = prices_df.pct_change().dropna()
        exp_returns = (returns_df.mean() * 252).values
        cov_matrix = (returns_df.cov() * 252).values
        efficient_frontier = mpt_optimizer.compute_efficient_frontier(exp_returns, cov_matrix, points=25)

        # Align lengths
        min_len = min(len(rl_values), len(mpt_values), len(eq_values), len(rp_values))

        # Assets correlation matrix
        corr_matrix = returns_df.corr().values.tolist()

        return JSONResponse(content={
            "dates": [d.strftime("%Y-%m-%d") for d in prices_df.index[-min_len:]],
            "assets": ["Cash"] + req.assets,
            "correlation_matrix": corr_matrix,
            "strategies": {
                "RL_Agent": {
                    "values": rl_values[:min_len],
                    "metrics": rl_results["metrics"],
                    "weights": rl_results["weights_history"][:min_len]
                },
                "Markowitz_MPT": {
                    "values": mpt_values[:min_len].tolist(),
                    "metrics": mpt_metrics,
                    "weights": mpt_weights[:min_len].tolist()
                },
                "Equal_Weight": {
                    "values": eq_values[:min_len].tolist(),
                    "metrics": eq_metrics
                },
                "Risk_Parity": {
                    "values": rp_values[:min_len].tolist(),
                    "metrics": rp_metrics
                }
            },
            "efficient_frontier": efficient_frontier,
            "training_history": agent.training_history
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Mount static directory for CSS, JS, etc.
if os.path.exists(WEB_DIR):
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
