"""Live market data download and volatility calibration (Yahoo Finance)."""

import datetime as dt
import math

import numpy as np
import yfinance as yf


def get_live_calibration(ticker: str, lookback_days: int = 365):
    
    end = dt.date.today()
    start = end - dt.timedelta(days=lookback_days)
    data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if data.empty:
        raise RuntimeError(f"No data returned for {ticker} — check the ticker / connection.")

    close = data["Close"].dropna()
    s0 = float(close.iloc[-1])  # latest real price
    log_ret = np.log(close / close.shift(1)).dropna()
    # .squeeze() keeps this robust whether yfinance returns a Series or DataFrame
    sigma = float(np.asarray(log_ret.std()).squeeze() * math.sqrt(252))
    return s0, sigma, close
