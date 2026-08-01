from __future__ import annotations

"""Vectorized, causal portfolio environment used to collect PPO trajectories.

At decision index ``t`` the observation ends at ``t-1``; an action trades at
prices[t] and realizes returns[t+1].  Keeping those three timestamps explicit
is the central guardrail against look-ahead bias in training and backtests.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch

from .config import Config
from .portfolio import execute_weights_with_costs, portfolio_weights_from_shares
from .reward import compute_reward_terms


@dataclass
class EnvState:
    """Batched observation plus the accounting state needed for one transition."""
    mkt_window: torch.Tensor  # [B, L, N, F]
    w_prev: torch.Tensor      # [B, N+1]
    q_prev: torch.Tensor      # [B, N]
    W_prev: torch.Tensor      # [B, 1]
    W_peak_prev: torch.Tensor # [B, 1]
    drawdown_prev: torch.Tensor # [B, 1]
    cash_age_prev: torch.Tensor  # [B, 1]
    turn_prev: torch.Tensor      # [B, 1]
    cost_ante_prev: torch.Tensor # [B, N]
    cost_post_prev: torch.Tensor # [B, N]
    r_next: torch.Tensor         # [B, N]
    prices: torch.Tensor         # [B, N]
    adv: torch.Tensor            # [B, N]
    selection_scores: torch.Tensor # [B, N]
    done: torch.Tensor           # [B, 1]


class VectorizedPortfolioEnv:
    """Run independent sampled market episodes in parallel on one device."""
    def __init__(
        self,
        prices: np.ndarray,
        features: np.ndarray,
        returns: np.ndarray,
        volumes: np.ndarray,
        cfg: Config,
        device: torch.device,
        selection_scores: np.ndarray | None = None,
    ):
        self.cfg = cfg
        self.device = device
        self.prices = torch.tensor(prices, device=device)
        self.features = torch.tensor(features, device=device)
        self.returns = torch.tensor(returns, device=device)
        self.volumes = torch.tensor(volumes, device=device)
        self.T, self.N = self.prices.shape
        if selection_scores is None:
            selection_scores = np.zeros((self.T, self.N), dtype=np.float32)
        if selection_scores.shape != (self.T, self.N):
            raise ValueError(
                f"selection_scores must have shape {(self.T, self.N)}, "
                f"got {selection_scores.shape}."
            )
        self.selection_scores = torch.tensor(selection_scores, device=device)
        self.B = cfg.batch_envs
        self.win_len = cfg.win_len
        self.episode_length = cfg.episode_length
        self.cash_tau = cfg.cash_tau
        self.lambda_cash = cfg.lambda_cash
        self.lambda_dd = cfg.lambda_dd
        self.lambda_turnover = cfg.lambda_turnover
        self.cash_age_cap = cfg.cash_age_cap
        self.cost_scale = cfg.cost_scale
        self.impact_k = cfg.impact_k
        self.impact_alpha = cfg.impact_alpha
        self.adv_participation_limit = cfg.adv_participation_limit

        self.ptrs: List[int] = []
        self.step_counts: List[int] = []

        self.base_w = torch.zeros(self.B, self.N + 1, device=device)
        self.base_w[:, 0] = 1.0
        self.w_prev = self.base_w.clone()
        self.q_prev = torch.zeros(self.B, self.N, device=device)
        self.W_prev = torch.ones(self.B, 1, device=device)
        self.W_peak_prev = torch.ones(self.B, 1, device=device)
        self.drawdown_prev = torch.zeros(self.B, 1, device=device)
        self.cash_age_prev = torch.zeros(self.B, 1, device=device)
        self.turn_prev = torch.zeros(self.B, 1, device=device)
        self.cost_ante_prev = torch.zeros(self.B, self.N, device=device)
        self.cost_post_prev = torch.zeros(self.B, self.N, device=device)
        self.state = None

    def _sample_start(self) -> int:
        # ptr = t, state uses prices[t] and next-period returns[t+1], so require t <= T-3
        return np.random.randint(self.win_len, self.T - 2)

    def reset(self) -> EnvState:
        """Start every parallel episode all-cash at a valid historical index."""
        self.ptrs = [self._sample_start() for _ in range(self.B)]
        self.step_counts = [0 for _ in range(self.B)]
        self.w_prev = self.base_w.clone()
        self.q_prev = torch.zeros_like(self.q_prev)
        self.W_prev = torch.ones_like(self.W_prev)
        self.W_peak_prev = torch.ones_like(self.W_peak_prev)
        self.drawdown_prev = torch.zeros_like(self.drawdown_prev)
        self.cash_age_prev = torch.zeros_like(self.cash_age_prev)
        self.turn_prev = torch.zeros_like(self.turn_prev)
        self.cost_ante_prev = torch.zeros_like(self.cost_ante_prev)
        self.cost_post_prev = torch.zeros_like(self.cost_post_prev)
        self.state = self._gather_state(torch.zeros(self.B, 1, device=self.device))
        return self.state

    def _gather_state(self, done_tensor: torch.Tensor) -> EnvState:
        """Materialize causal observations for the current per-environment pointers."""
        win_list, r_list, p_list, adv_list, score_list = [], [], [], [], []
        for idx in self.ptrs:
            # ``features[idx-win_len:idx]`` ends at idx-1; labels/returns are
            # deliberately outside this state and arrive only during settlement.
            win_list.append(self.features[idx - self.win_len: idx])
            # next-period return for action at time idx (hold from idx -> idx+1)
            r_list.append(self.returns[idx + 1])
            p_list.append(self.prices[idx])
            adv_list.append(self.volumes[idx])
            score_list.append(self.selection_scores[idx])
        mkt_window = torch.stack(win_list, dim=0)
        r_next = torch.stack(r_list, dim=0)
        prices = torch.stack(p_list, dim=0)
        adv = torch.stack(adv_list, dim=0)
        selection_scores = torch.stack(score_list, dim=0)
        current_w_prev = portfolio_weights_from_shares(self.q_prev, prices, self.W_prev)
        self.w_prev = current_w_prev
        return EnvState(
            mkt_window=mkt_window,
            w_prev=current_w_prev,
            q_prev=self.q_prev,
            W_prev=self.W_prev,
            W_peak_prev=self.W_peak_prev,
            drawdown_prev=self.drawdown_prev,
            cash_age_prev=self.cash_age_prev,
            turn_prev=self.turn_prev,
            cost_ante_prev=self.cost_ante_prev,
            cost_post_prev=self.cost_post_prev,
            r_next=r_next,
            prices=prices,
            adv=adv,
            selection_scores=selection_scores,
            done=done_tensor,
        )

    def step(self, w_exec: torch.Tensor) -> Tuple[EnvState, torch.Tensor, Dict[str, torch.Tensor]]:
        """Execute action at t, settle t→t+1, and advance or reset each episode."""
        state = self.state
        # Read the current batched environment state assembled at time t.
        # Action w_exec is executed at prices[t] and then held over (t -> t+1), receiving returns[t+1].
        execution = execute_weights_with_costs(
            w_exec,
            # Translate target weights into executable shares and trading-cost components.
            state.q_prev,
            # Compare against previous holdings to find how much we need to trade.
            state.prices,
            state.W_prev,
            # Use current prices as execution prices.
            state.adv,
            # Use current volume / ADV proxy for impact calculation.
            self.impact_k,
            # Impact coefficient from config.
            self.impact_alpha,
            # Impact nonlinearity from config.
            self.adv_participation_limit,
        )
        w_exec = execution.w_exec
        q = execution.q
        dq = execution.dq
        c_post = execution.c_post
        c_ante = execution.c_ante
        c_impact = execution.c_impact
        c_tot = execution.c_tot
        # Use liquidity-capped execution weights for reward, wealth, and next state.
        w_exec_risk = w_exec[:, 1:]
        # Drop the cash column and keep only risky-asset weights.
        g = torch.sum(w_exec_risk * state.r_next, dim=-1, keepdim=True)
        # Compute portfolio gross return contribution from risky assets over the next step.
        gross = 1.0 + g
        # Convert return contribution into gross wealth multiplier.

        # Transaction costs are treated as true cash losses (additive in wealth space).
        c_post = self.cost_scale * c_post
        # Apply global transaction-cost scale for cost ablation experiments.
        c_ante = self.cost_scale * c_ante
        # Keep ante diagnostics consistent with the selected cost setting.
        c_impact = self.cost_scale * c_impact
        # Scale market-impact costs as part of the same friction toggle.
        c_tot = self.cost_scale * c_tot
        # Use scaled total costs in wealth transition and reward.

        terms = compute_reward_terms(
            W_prev=state.W_prev,
            W_peak_prev=state.W_peak_prev,
            gross=gross,
            cost_total=c_tot,
            w_exec=w_exec,
            w_prev=state.w_prev,
            cash_age_prev=state.cash_age_prev,
            cfg=self.cfg,
        )
        bankrupt = terms.bankrupt
        log_term = terms.log_term
        W_peak_next = terms.W_peak_next
        drawdown = terms.drawdown
        log_gross = terms.log_gross
        cash_age = terms.cash_age
        pen_cash = terms.pen_cash
        pen_dd = terms.pen_dd
        turnover = terms.turnover_l1
        pen_turnover = terms.pen_turnover
        reward = terms.reward_env

        # Wealth update uses true cash loss for costs; shaping penalty is not applied to wealth.
        W = torch.where(
            bankrupt,
            torch.zeros_like(terms.W_next_raw),
            terms.W_next_raw,
        )
        # Once bankrupt, snap wealth to zero instead of keeping a tiny clamped value.
        done_flags: List[bool] = []
        # Collect per-environment termination flags.
        bankrupt_flags = bankrupt.squeeze(-1).detach().cpu().tolist()
        # Convert bankrupt tensor to Python booleans for control flow below.
        for i in range(self.B):
            # Step through each parallel environment independently.
            done = (self.ptrs[i] + 2 >= self.T) or (self.step_counts[i] + 1 >= self.episode_length) or bool(bankrupt_flags[i])
            # End an episode if we run out of future data, hit max episode length, or go bankrupt.
            done_flags.append(done)
            # Record the termination decision for this environment.
            if done:
                self.ptrs[i] = self._sample_start()
                # Restart terminated environments from a new random valid start index.
                self.step_counts[i] = 0
                # Reset episode step counter.
                self.w_prev[i] = self.base_w[i]
                # Reset weights to the default all-cash allocation.
                self.q_prev[i] = torch.zeros(self.N, device=self.device)
                # Reset share holdings to zero.
                self.W_prev[i] = 1.0
                # Reset wealth to one unit of capital.
                self.W_peak_prev[i] = 1.0
                # Reset running wealth peak.
                self.drawdown_prev[i] = 0.0
                # Reset drawdown state.
                self.cash_age_prev[i] = 0.0
                # Reset consecutive cash-holding age.
                self.turn_prev[i] = 0.0
                # Reset turnover memory.
                self.cost_ante_prev[i] = 0.0
                # Reset ante cost diagnostics.
                self.cost_post_prev[i] = 0.0
                # Reset post cost diagnostics.
            else:
                self.ptrs[i] += 1
                # Advance surviving environments to the next market index.
                self.step_counts[i] += 1
                # Increment episode step count.
                self.w_prev[i] = w_exec[i].detach()
                # Store executed weights as previous weights for the next step.
                self.q_prev[i] = q[i].detach()
                # Store current share holdings for next-step cost computation.
                self.W_prev[i] = W[i].detach()
                # Carry forward realized wealth.
                self.W_peak_prev[i] = W_peak_next[i].detach()
                # Carry forward updated peak wealth.
                self.drawdown_prev[i] = drawdown[i].detach()
                # Carry forward updated drawdown.
                self.cash_age_prev[i] = cash_age[i].detach()
                # Carry forward cash-holding age.
                self.turn_prev[i] = turnover[i].detach()
                # Carry forward turnover diagnostic.
                self.cost_ante_prev[i] = c_ante[i].detach()
                # Carry forward ante cost diagnostic.
                self.cost_post_prev[i] = c_post[i].detach()
                # Carry forward post cost diagnostic.

        done_tensor = torch.tensor(done_flags, device=self.device, dtype=torch.float32).unsqueeze(-1)
        # Convert Python termination flags back into a batched tensor for the next state.
        self.state = self._gather_state(done_tensor)
        # Assemble the next observation batch using the updated pointers and state variables.
        info = {
            "log_term": log_term,
            # Net log-wealth growth after costs.
            "log_gross": log_gross,
            # Friction-free log return diagnostic.
            "gross": gross,
            # Gross multiplicative return before costs.
            "bankrupt": bankrupt.float(),
            # Bankruptcy indicator as float tensor.
            "cost_total_rate": c_tot,
            # Total transaction cost rate.
            "c_impact": c_impact,
            # Market-impact component of cost.
            "pen_cash": pen_cash,
            # Cash-holding shaping penalty.
            "pen_dd": pen_dd,
            # Drawdown shaping penalty.
            "pen_turnover": pen_turnover,
            # Turnover shaping penalty.
            "cash_age": cash_age,
            # Consecutive high-cash duration.
            "turnover": turnover,
            # L1 portfolio turnover.
            "turnover_one_way": terms.turnover_one_way,
            # Standard one-way turnover, equal to half of L1 weight change.
            "dq": dq,
            # Executed share change.
            "c_post": c_post,
            # Post-trade fee breakdown by asset.
            "w_exec": w_exec,
            # Actual executed weights after liquidity limits.
            "liquidity_clip_fraction": execution.liquidity_clip_fraction,
            # Fraction of assets whose requested trade was clipped by ADV participation.
            "liquidity_max_participation": execution.liquidity_max_participation,
            # Maximum realized ADV participation across assets.
            "drawdown": drawdown,
            # Current drawdown state.
            "W_peak": W_peak_next,
            # Updated running peak wealth.
        }
        return self.state, reward, info
        # Return next state, scalar reward tensor, and diagnostics.
