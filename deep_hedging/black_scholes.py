"""Black-Scholes pricing and delta (PyTorch, float64)."""
import math
import torch
def _norm_cdf(x):
    return 0.5*(1.0+torch.erf(x/math.sqrt(2.0)))

def bs_price(s, k, t, sigma, r=0.0):
    s,k,t,sigma=[torch.as_tensor(v,dtype=torch.float64) for v in (s,k,t,sigma)]
    t=torch.clamp(t,min=1e-12)
    d1=(torch.log(s/k)+(r+0.5*sigma**2)*t)/(sigma*torch.sqrt(t))
    d2=d1-sigma * torch.sqrt(t)
    return s*_norm_cdf(d1)-k*torch.exp(-r*t)*_norm_cdf(d2)

def bs_delta(s, k, t, sigma, r=0.0):
    s, k, t, sigma = [torch.as_tensor(v, dtype=torch.float64) for v in (s, k, t, sigma)]
    t=torch.clamp(t, min=1e-12)
    d1=(torch.log(s/k)+(r+0.5*sigma**2)*t)/(sigma * torch.sqrt(t))
    return _norm_cdf(d1)
