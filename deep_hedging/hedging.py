"""P&L engines for the neural hedger and the Black-Scholes delta benchmark."""

import torch

from .black_scholes import bs_delta


def deep_hedge_pnl(policy, spot, payoff, premium, dt_, cost_rate):
    """Terminal P&L of the neural hedging policy, including transaction costs."""
    n_paths, n_nodes = spot.shape
    n_steps = n_nodes - 1
    s0 = spot[:, 0]
    holding = torch.zeros(n_paths)
    cash = torch.full((n_paths,), float(premium))
    for t in range(n_steps):
        ttm = (n_steps - t) * dt_
        x = torch.stack(
            [
                torch.log(spot[:, t] / s0),
                torch.full((n_paths,), ttm),
                holding,
            ],
            dim=1,
        )
        new_holding = policy(x)
        trade = new_holding - holding
        cash = cash - trade * spot[:, t] - cost_rate * torch.abs(trade) * spot[:, t]
        holding = new_holding
    terminal = spot[:, -1]
    cash = cash + holding * terminal - cost_rate * torch.abs(holding) * terminal
    return cash - payoff


def delta_hedge_pnl(spot, payoff, premium, strike, sigma, maturity, n_steps, cost_rate):
    """Terminal P&L of a Black-Scholes delta hedge under the same cost model."""
    n_paths = spot.shape[0]
    dt_ = maturity / n_steps
    holding = torch.zeros(n_paths)
    cash = torch.full((n_paths,), float(premium))
    for t in range(n_steps):
        ttm = (n_steps - t) * dt_
        target = bs_delta(spot[:, t].double(), strike, ttm, sigma).float()
        trade = target - holding
        cash = cash - trade * spot[:, t] - cost_rate * torch.abs(trade) * spot[:, t]
        holding = target
    terminal = spot[:, -1]
    cash = cash + holding * terminal - cost_rate * torch.abs(holding) * terminal
    return cash - payoff


def entropic_risk(pnl, lam: float = 1.0):
    """Entropic risk measure (log-sum-exp stabilised)."""
    x = -lam * pnl
    m = torch.max(x).detach()
    return (m + torch.log(torch.mean(torch.exp(x - m)))) / lam
