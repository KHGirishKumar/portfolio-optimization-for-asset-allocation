import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional

class MarketDataGenerator:
    """
    Generates realistic multi-asset financial time series with stylized facts:
    - Cross-asset correlation via Cholesky decomposition
    - Market regimes (Bullish, Bearish shock, High Volatility sideways)
    - Volatility clustering & fat tails
    - Technical indicator feature extraction for RL observation state
    """
    
    DEFAULT_ASSETS = ["AAPL", "MSFT", "GOOGL", "NVDA", "GLD", "TLT", "BTC"]

    def __init__(self, seed: Optional[int] = 42):
        self.rng = np.random.default_rng(seed)

    def generate_market_data(
        self,
        assets: Optional[List[str]] = None,
        num_days: int = 1260,  # ~5 trading years
        initial_prices: Optional[Dict[str, float]] = None,
        regime_sequence: Optional[List[Tuple[str, int]]] = None
    ) -> pd.DataFrame:
        """
        Generates simulated daily closing prices for requested assets across market regimes.
        """
        if assets is None:
            assets = self.DEFAULT_ASSETS

        num_assets = len(assets)
        if initial_prices is None:
            default_init = {
                "AAPL": 150.0, "MSFT": 280.0, "GOOGL": 120.0,
                "NVDA": 180.0, "GLD": 170.0, "TLT": 100.0, "BTC": 30000.0,
                "SPY": 400.0, "AMZN": 130.0, "TSLA": 220.0
            }
            initial_prices = {a: default_init.get(a, 100.0) for a in assets}

        # Asset characteristics: [Annual Drift mu, Annual Volatility sigma]
        asset_params = {
            "AAPL": (0.18, 0.24),
            "MSFT": (0.19, 0.22),
            "GOOGL": (0.15, 0.25),
            "NVDA": (0.35, 0.42),
            "AMZN": (0.16, 0.28),
            "TSLA": (0.28, 0.50),
            "GLD": (0.07, 0.14),
            "TLT": (0.03, 0.13),
            "BTC": (0.45, 0.65),
            "SPY": (0.12, 0.17)
        }

        # Build correlation matrix
        corr = np.eye(num_assets)
        for i in range(num_assets):
            for j in range(i + 1, num_assets):
                a1, a2 = assets[i], assets[j]
                # High tech correlation
                if a1 in ["AAPL", "MSFT", "GOOGL", "NVDA", "AMZN", "TSLA"] and a2 in ["AAPL", "MSFT", "GOOGL", "NVDA", "AMZN", "TSLA"]:
                    c = 0.65 + self.rng.uniform(-0.1, 0.1)
                # Bonds & Gold negative or low correlation to equities
                elif (a1 in ["GLD", "TLT"] and a2 not in ["GLD", "TLT"]) or (a2 in ["GLD", "TLT"] and a1 not in ["GLD", "TLT"]):
                    c = -0.15 + self.rng.uniform(-0.1, 0.15)
                # BTC moderate tech correlation with high idiosyncratic risk
                elif a1 == "BTC" or a2 == "BTC":
                    c = 0.30 + self.rng.uniform(-0.1, 0.1)
                else:
                    c = 0.40
                corr[i, j] = c
                corr[j, i] = c

        # Ensure positive semi-definite
        min_eig = np.min(np.real(np.linalg.eigvals(corr)))
        if min_eig < 1e-4:
            corr += (1e-4 - min_eig) * np.eye(num_assets)
            D = np.diag(1.0 / np.sqrt(np.diag(corr)))
            corr = D @ corr @ D

        L = np.linalg.cholesky(corr)

        # Regimes: (name, duration_days, drift_mult, vol_mult)
        if regime_sequence is None:
            # Bull Market (400d) -> Bear Crash (150d) -> Recovery (350d) -> High Vol Stagnation (200d) -> Tech Expansion (160d)
            regime_sequence = [
                ("Bull Expansion", int(num_days * 0.32), 1.3, 0.85),
                ("Crash / Stress Shock", int(num_days * 0.14), -2.2, 2.4),
                ("Post-Crash Recovery", int(num_days * 0.28), 1.5, 1.2),
                ("High Inflation / Volatility", int(num_days * 0.16), 0.1, 1.6),
                ("Tech Bull Cycle", num_days - (int(num_days * 0.32) + int(num_days * 0.14) + int(num_days * 0.28) + int(num_days * 0.16)), 1.4, 0.95),
            ]

        dt = 1.0 / 252.0
        prices_matrix = np.zeros((num_days, num_assets))
        current_prices = np.array([initial_prices[a] for a in assets], dtype=float)
        prices_matrix[0] = current_prices

        step = 1
        for regime_name, duration, drift_mult, vol_mult in regime_sequence:
            end_step = min(num_days, step + duration)
            for t in range(step, end_step):
                # Standard independent normals
                z_raw = self.rng.standard_normal(num_assets)
                # Fat tails injection (Student-t jump) with small probability
                if self.rng.random() < 0.05:
                    z_raw += self.rng.standard_t(df=4, size=num_assets) * 0.5

                # Correlated shocks
                z = L @ z_raw

                # Individual asset daily drift and volatility
                mu = np.array([asset_params.get(a, (0.12, 0.20))[0] * drift_mult for a in assets])
                sigma = np.array([asset_params.get(a, (0.12, 0.20))[1] * vol_mult for a in assets])

                # Geometric Brownian Motion step
                daily_return = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
                current_prices = current_prices * np.exp(daily_return)
                # Keep floor
                current_prices = np.maximum(current_prices, 1.0)
                prices_matrix[t] = current_prices

            step = end_step
            if step >= num_days:
                break

        # Generate business calendar dates
        start_date = pd.Timestamp("2021-01-04")
        dates = pd.bdate_range(start=start_date, periods=num_days)

        df = pd.DataFrame(prices_matrix, index=dates, columns=assets)
        return df

    @staticmethod
    def extract_features(price_df: pd.DataFrame, lookback: int = 30) -> np.ndarray:
        """
        Extracts multi-channel normalized features tensor for RL agent observation:
        Channels:
        0: Normalized relative price (P_t / P_{t-1})
        1: Return over lookback window (P_t / P_{t-k} - 1)
        2: Rolling Volatility (annualized, 15-day window)
        3: RSI normalized [0, 1]
        4: Moving Average Ratio (SMA_10 / SMA_30 - 1)
        
        Returns:
            tensor of shape (T, num_assets, num_features)
        """
        assets = price_df.columns.tolist()
        num_days, num_assets = price_df.shape
        num_features = 5

        features = np.zeros((num_days, num_assets, num_features), dtype=np.float32)

        # 1. Relative price P_t / P_{t-1}
        rel_prices = (price_df / price_df.shift(1).bfill()).values
        features[:, :, 0] = np.nan_to_num(rel_prices, nan=1.0)

        # 2. Return over lookback
        k_return = (price_df / price_df.shift(lookback).bfill() - 1.0).values
        features[:, :, 1] = np.clip(np.nan_to_num(k_return, nan=0.0), -2.0, 2.0)

        # 3. Rolling Volatility (15-day)
        log_ret = np.log(price_df / price_df.shift(1)).fillna(0)
        roll_vol = (log_ret.rolling(window=15, min_periods=2).std() * np.sqrt(252)).bfill().fillna(0.2).values
        features[:, :, 2] = np.clip(roll_vol, 0.0, 3.0)

        # 4. RSI (14-day)
        delta = price_df.diff().fillna(0)
        gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=2).mean().bfill()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=2).mean().bfill()
        rs = gain / (loss + 1e-8)
        rsi = (100 - (100 / (1 + rs))) / 100.0  # Normalized [0, 1]
        features[:, :, 3] = np.nan_to_num(rsi.values, nan=0.5)

        # 5. SMA Ratio (SMA_10 / SMA_30 - 1)
        sma10 = price_df.rolling(window=10, min_periods=1).mean()
        sma30 = price_df.rolling(window=30, min_periods=1).mean()
        sma_ratio = (sma10 / sma30 - 1.0).values
        features[:, :, 4] = np.clip(np.nan_to_num(sma_ratio, nan=0.0), -0.5, 0.5)

        return features
