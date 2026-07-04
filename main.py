

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # fix Anaconda OpenMP clash

import argparse
import datetime as dt

import matplotlib

matplotlib.use("Agg")  # save to file, no GUI window needed
import matplotlib.pyplot as plt
import numpy as np
import torch

from deep_hedging.black_scholes import bs_price
from deep_hedging.data import get_live_calibration
from deep_hedging.hedging import deep_hedge_pnl, delta_hedge_pnl, entropic_risk
from deep_hedging.models import HedgingMLP
from deep_hedging.simulation import simulate_gbm


def parse_args():
    p = argparse.ArgumentParser(description="Deep hedging vs Black-Scholes delta hedging")
    p.add_argument("--ticker",default="AAPL",help="Yahoo Finance ticker (e.g. MSFT, NVDA, TSLA)")
    p.add_argument("--maturity",type=float,default=30/365,help="Option life in years")
    p.add_argument("--steps",type=int,default=30,help="Number of rebalancing steps")
    p.add_argument("--cost",type=float,default=0.02,help="Proportional transaction cost")
    p.add_argument("--epochs",type=int,default=600,help="Training epochs")
    p.add_argument("--lr",type=float,default=5e-4,help="Learning rate")
    p.add_argument("--paths",type=int,default=8192,help="Training paths per epoch")
    p.add_argument("--test-paths",type=int,default=100_000,help="Evaluation paths")
    p.add_argument("--seed",type=int,default=0,help="Random seed")
    p.add_argument("--out",default="outputs/hedging_result.png", help="Output plot path")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    print(f"Fetching live data for {args.ticker} ...")
    s0,sigma,close = get_live_calibration(args.ticker)
    strike =round(s0)  # at-the-money option
    dt_=args.maturity / args.steps
    premium = float(bs_price(s0, strike, args.maturity, sigma))

    print(f"\n--- LIVE CALIBRATION ({dt.date.today()}) ---")
    print(f"{args.ticker} last price:{s0:.2f}")
    print(f"Realised vol(1yr) : {sigma*100:.1f}%")
    print(f"ATM strike:{strike}")
    print(f"BS call premium: {premium:.4f}")
    print(f"Transaction cost:{args.cost*100:.1f}%\n")

    # training
    policy = HedgingMLP()
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    gen = torch.Generator().manual_seed(args.seed)

    for epoch in range(args.epochs):
        spot=simulate_gbm(s0,sigma,args.maturity,args.steps,args.paths gen)
        payoff=torch.clamp(spot[:, -1] - strike, min=0.0)
        loss=entropic_risk(deep_hedge_pnl(policy, spot,payoff,premium,dt_, args.cost))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        opt.step()
        sched.step()
        if epoch % 50 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:3d} | risk {loss.item():.4f}")

    # evaluation on fresh paths
    gen2 = torch.Generator().manual_seed(args.seed + 999)
    spot = simulate_gbm(s0, sigma, args.maturity, args.steps, args.test_paths, gen2)
    payoff = torch.clamp(spot[:, -1] - strike, min=0.0)
    policy.eval()
    with torch.no_grad():
        deep = deep_hedge_pnl(policy, spot, payoff, premium, dt_, args.cost)
    delta = delta_hedge_pnl(
        spot, payoff, premium, strike, sigma, args.maturity, args.steps, args.cost
    )

    print(f"\n=== {args.ticker}|{args.test_paths:,} test paths ===")
    print(f"{'metric':<12}{'deep':>10}{'delta':>10}")
    print(f"{'mean P&L':<12}{deep.mean():>10.3f}{delta.mean():>10.3f}")
    print(f"{'std P&L':<12}{deep.std():>10.3f}{delta.std():>10.3f}")
    print(f"{'entropic':<12}{entropic_risk(deep):>10.3f}{entropic_risk(delta):>10.3f}")

    # PLoting
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    d_np, x_np = deep.numpy(), delta.numpy()
    lo, hi = min(d_np.min(), x_np.min()), max(d_np.max(), x_np.max())
    bins = np.linspace(lo, hi, 120)
    plt.figure(figsize=(8, 5))
    plt.hist(
        x_np, bins=bins, alpha=0.55, color="#dc2626", density=True,
        label=f"Delta hedge (entropic {float(entropic_risk(delta)):.2f})",
    )
    plt.hist(
        d_np, bins=bins, alpha=0.55, color="#2563eb", density=True,
        label=f"Deep hedge (entropic {float(entropic_risk(deep)):.2f})",
    )
    plt.axvline(0, color="black", lw=1, ls="--", alpha=0.6)
    plt.xlabel("Terminal hedged P&L")
    plt.ylabel("Density")
    plt.title(f"Deep hedging {args.ticker} — live vol {sigma * 100:.1f}%, cost {args.cost * 100:.1f}%")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=130)
    print(f"\nSaved plot -> {args.out}")


if __name__ == "__main__":
    main()
