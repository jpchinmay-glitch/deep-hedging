"""Path simulation calibrated to live market parameters."""

import torch

def simulate_gbm(s0, sigma, maturity, n_steps, n_paths, gen=None):
    dt_ = maturity / n_steps
    z = torch.randn(n_paths, n_steps, generator=gen)
    log_incr = (-0.5 * sigma**2) * dt_ + sigma * dt_**0.5 * z
    s = s0 * torch.exp(torch.cumsum(log_incr, dim=1))
    return torch.cat([torch.full((n_paths, 1), float(s0)), s], dim=1)
