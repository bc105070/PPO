from __future__ import annotations

import math
import random

import numpy as np
import torch
from torch.distributions import Normal

from .config import DQ_STEP, EPS


def ceil_cent(x: torch.Tensor) -> torch.Tensor:
    return torch.ceil(100.0 * x) / 100.0


def round_to_step(q: torch.Tensor, step: float = DQ_STEP) -> torch.Tensor:
    return torch.round(q / step) * step


def gaussian_logprob(a: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    dist = Normal(mu, sigma)
    return dist.log_prob(a).sum(-1, keepdim=True)


def gaussian_entropy(sigma: torch.Tensor) -> torch.Tensor:
    return 0.5 + 0.5 * torch.log(2 * math.pi * sigma * sigma + EPS)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def featurize_all_assets(mkt_window: torch.Tensor) -> torch.Tensor:
    # mkt_window: [B, L, N, F_raw] -> flatten over assets
    B, L, N, F = mkt_window.shape
    return mkt_window.reshape(B, L, N * F)
