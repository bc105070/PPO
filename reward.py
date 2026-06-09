import numpy as np
from env_state import EnvState
from projection import qp_project

EPS = 1e-8

g = np.sum(state.w_prev * state.r_next, axis=-1, keepdims=True)   # [B,1]
log_term = np.log(1.0 + g + EPS)                                  # [B,1]

W = state.W_prev * (1.0 + g)
W_peak = np.maximum(state.W_peak, W)
DD = (W_peak - W) / (W_peak + EPS)

S = np.maximum(S_MIN, (1.0 - alpha_s) * state.S_prev + alpha_s * np.abs(log_term))

beta = beta0 + (beta1 - beta0) * np.clip(iter_k / beta_warmup, 0.0, 1.0)

dd_excess = np.maximum(0.0, DD - DD_MAX)
penalty = beta * dd_excess / (EPS + S)

reward = log_term - penalty
