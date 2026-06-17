from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from .config import Config, EPS, EPS_GROSS, EPS_WEALTH
from .env import EnvState, VectorizedPortfolioEnv
from .models import ActorCritic, PatchTST
from .portfolio import execute_weights_with_costs, knobs_to_weights
from .utils import featurize_all_assets, gaussian_entropy, gaussian_logprob


class RolloutBuffer:
    def __init__(self):
        self.data: Dict[str, List[torch.Tensor]] = {}

    def add(self, entry: Dict[str, torch.Tensor]) -> None:
        for k, v in entry.items():
            self.data.setdefault(k, []).append(v)

    def stacked(self, key: str) -> torch.Tensor:
        return torch.stack(self.data[key], dim=0)

    def compute_gae(self, gamma: float, lam: float, v_boot: torch.Tensor) -> None:
        rewards = self.stacked("r")  # [T, B, 1]
        values = self.stacked("v")
        dones = self.stacked("done")
        T, B, _ = rewards.shape

        adv = torch.zeros_like(rewards)
        gae = torch.zeros(B, 1, device=rewards.device)
        v_next = v_boot
        for t in reversed(range(T)):
            delta = rewards[t] + gamma * v_next * (1.0 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1.0 - dones[t]) * gae
            adv[t] = gae
            v_next = values[t]
        ret = adv + values
        self.data["adv"] = [a.detach() for a in adv]
        self.data["ret"] = [r.detach() for r in ret]

    def iter_minibatches(self, batch_size: int):
        flat = {}
        T = len(self.data["r"])
        B = self.data["r"][0].shape[0]
        for k, lst in self.data.items():
            x = torch.stack(lst, dim=0)
            flat[k] = x.reshape(T * B, *x.shape[2:])
        idx = torch.randperm(T * B)
        for start in range(0, T * B, batch_size):
            mb_idx = idx[start:start + batch_size]
            yield {k: v[mb_idx] for k, v in flat.items()}

    def mean(self, key: str) -> torch.Tensor:
        return self.stacked(key).mean()

    def median(self, key: str) -> torch.Tensor:
        x = self.stacked(key)
        return x.median()



def build_xz(state: EnvState) -> Tuple[torch.Tensor, torch.Tensor]:
    # x: [B, L, F_flat]
    x = featurize_all_assets(state.mkt_window)
    # z: [B, internal_dim]
    z = torch.cat([
        state.w_prev[:, 1:],
        state.w_prev[:, :1],
        torch.log(state.W_prev + EPS),
        state.drawdown_prev,
        state.cash_age_prev,
        state.turn_prev,
        state.cost_ante_prev,
        state.cost_post_prev,
    ], dim=-1)
    return x, z


def build_h_from_xz(x: torch.Tensor, z: torch.Tensor, patchtst: PatchTST) -> torch.Tensor:
    e = patchtst(x)
    return torch.cat([e, z], dim=-1)


def build_ht(state: EnvState, patchtst: PatchTST) -> torch.Tensor:
    x, z = build_xz(state)
    return build_h_from_xz(x, z, patchtst)


def _counterfactual_reward_terms(
    state: EnvState,
    w_real: torch.Tensor,
    execution,
    cfg: Config,
) -> Dict[str, torch.Tensor]:
    w_risk = w_real[:, 1:]
    gross_return = torch.sum(w_risk * state.r_next, dim=-1, keepdim=True)
    gross = 1.0 + gross_return

    c_impact = cfg.cost_scale * execution.c_impact
    c_tot = cfg.cost_scale * execution.c_tot
    W_next_raw = state.W_prev * gross - c_tot
    W_next_clamped = torch.clamp(W_next_raw, min=EPS_WEALTH)
    log_term = torch.log(W_next_clamped) - torch.log(state.W_prev + EPS_WEALTH)
    W_peak_next = torch.maximum(state.W_peak_prev, W_next_clamped)
    drawdown = 1.0 - W_next_clamped / (W_peak_next + EPS_WEALTH)
    log_gross = torch.log(torch.clamp(gross, min=EPS_GROSS))

    w0 = w_real[:, :1]
    cash_holding = (w0 >= cfg.cash_tau).float()
    cash_age = cash_holding * (state.cash_age_prev + 1.0)
    pen_cash = cfg.lambda_cash * w0 * cash_age
    pen_dd = cfg.lambda_dd * drawdown
    turnover = torch.sum(torch.abs(w_real - state.w_prev), dim=-1, keepdim=True)
    pen_turnover = cfg.lambda_turnover * turnover
    reward_env = log_term - pen_cash - pen_dd - pen_turnover

    abs_risk = torch.abs(w_risk)
    risk_abs_exposure = torch.sum(abs_risk, dim=-1, keepdim=True)
    long_exposure = torch.relu(w_risk).sum(dim=-1, keepdim=True)
    short_exposure = torch.relu(-w_risk).sum(dim=-1, keepdim=True)
    max_abs_weight = torch.max(abs_risk, dim=-1, keepdim=True).values
    concentration = torch.sum(abs_risk * abs_risk, dim=-1, keepdim=True) / torch.clamp(risk_abs_exposure * risk_abs_exposure, min=EPS)

    return {
        "reward_env": reward_env,
        "log_term": log_term,
        "log_gross": log_gross,
        "gross_return": gross_return,
        "cost_total_rate": c_tot,
        "c_impact": c_impact,
        "pen_cash": pen_cash,
        "pen_dd": pen_dd,
        "pen_turnover": pen_turnover,
        "turnover": turnover,
        "drawdown": drawdown,
        "cash": w0,
        "risk_abs_exposure": risk_abs_exposure,
        "long_exposure": long_exposure,
        "short_exposure": short_exposure,
        "net_risk_exposure": torch.sum(w_risk, dim=-1, keepdim=True),
        "max_abs_weight": max_abs_weight,
        "weight_concentration": concentration,
    }


@torch.no_grad()
def collect_rollout(
    env: VectorizedPortfolioEnv,
    policy: ActorCritic,
    patchtst: PatchTST,
    cfg: Config,
    lam_short: float = 0.0,
    track_weights: bool = False,
):
    buffer = RolloutBuffer()
    weights_log = []
    state = env.state

    S_MAX = (cfg.l_max - 1.0) / 2.0

    for _ in range(cfg.rollout_len):
        x, z = build_xz(state)
        h = build_h_from_xz(x, z, patchtst)

        mu_a, sigma_a, v = policy(h)
        a, logp, ent = policy.sample(mu_a, sigma_a)
        w_exec_mu, _c_mu_target, s_mu, _tilde_w_mu, _p_mu, _n_mu = knobs_to_weights(
            mu_a,
            S_MAX=S_MAX,
            s_min_frac=cfg.s_min_frac,
        )

        w_exec, c, s, tilde_w, p, n = knobs_to_weights(
            a,
            S_MAX=S_MAX,
            s_min_frac=cfg.s_min_frac,
        )
        next_state, r_env, info = env.step(w_exec)
        w_real = info["w_exec"]
        execution_mu = execute_weights_with_costs(
            w_exec_mu,
            state.q_prev,
            state.prices,
            state.W_prev,
            state.adv,
            cfg.impact_k,
            cfg.impact_alpha,
            cfg.adv_participation_limit,
        )
        w_real_mu = execution_mu.w_exec
        terms_mu = _counterfactual_reward_terms(state, w_real_mu, execution_mu, cfg)

        # Shorting is available to the policy, but the target constraint is optional.
        # With the default short_target_frac=0, this records diagnostics without forcing short exposure.
        w_risk = w_real[:, 1:]
        S_real = torch.relu(-w_risk).sum(dim=-1, keepdim=True)
        w_risk_mu = w_real_mu[:, 1:]
        S_real_mu = torch.relu(-w_risk_mu).sum(dim=-1, keepdim=True)
        S_target = cfg.short_target_frac * (1.0 - c)
        g_short = S_target - S_real  # should be <= 0
        pen_short = float(lam_short) * torch.relu(g_short)

        # lightweight separation regularizer: discourage overlap between p and n
        overlap = torch.sum(p * n, dim=-1, keepdim=True)
        pen_sep = cfg.sep_coef * overlap

        r = r_env - pen_short - pen_sep
        turnover_sample = info["turnover"]
        turnover_mu = torch.sum(torch.abs(w_real_mu - state.w_prev), dim=-1, keepdim=True)
        cash_sample = w_real[:, :1]
        cash_mu = w_real_mu[:, :1]
        sample_abs_risk = torch.abs(w_risk)
        risk_abs_exposure = torch.sum(sample_abs_risk, dim=-1, keepdim=True)
        long_exposure = torch.relu(w_risk).sum(dim=-1, keepdim=True)
        max_abs_weight = torch.max(sample_abs_risk, dim=-1, keepdim=True).values
        weight_concentration = torch.sum(sample_abs_risk * sample_abs_risk, dim=-1, keepdim=True) / torch.clamp(risk_abs_exposure * risk_abs_exposure, min=EPS)
        gross_return = info["gross"] - 1.0

        if track_weights:
            weights_log.append(w_real.mean(dim=0).detach().cpu().numpy())

        buffer.add({
            "x": x.detach(),
            "z": z.detach(),
            "a": a.detach(),
            "logp": logp.detach(),
            "v": v.detach(),
            "r": r.detach(),
            "r_env": r_env.detach(),
            "r_env_mu": terms_mu["reward_env"].detach(),
            "pen_short": pen_short.detach(),
            "pen_sep": pen_sep.detach(),
            "S_real": S_real.detach(),
            "S_real_mu": S_real_mu.detach(),
            "S_target": S_target.detach(),
            "g_short": g_short.detach(),
            "overlap": overlap.detach(),
            "s": s.detach(),
            "s_mu": s_mu.detach(),
            "c": c.detach(),
            "cash_sample": cash_sample.detach(),
            "cash_mu": cash_mu.detach(),
            "turnover_mu": turnover_mu.detach(),
            "gross_return": gross_return.detach(),
            "gross_return_mu": terms_mu["gross_return"].detach(),
            "log_term_mu": terms_mu["log_term"].detach(),
            "cost_total_rate_mu": terms_mu["cost_total_rate"].detach(),
            "c_impact_mu": terms_mu["c_impact"].detach(),
            "pen_cash_mu": terms_mu["pen_cash"].detach(),
            "pen_dd_mu": terms_mu["pen_dd"].detach(),
            "pen_turnover_mu": terms_mu["pen_turnover"].detach(),
            "drawdown_mu": terms_mu["drawdown"].detach(),
            "risk_abs_exposure": risk_abs_exposure.detach(),
            "risk_abs_exposure_mu": terms_mu["risk_abs_exposure"].detach(),
            "long_exposure": long_exposure.detach(),
            "long_exposure_mu": terms_mu["long_exposure"].detach(),
            "net_risk_exposure": torch.sum(w_risk, dim=-1, keepdim=True).detach(),
            "net_risk_exposure_mu": terms_mu["net_risk_exposure"].detach(),
            "max_abs_weight": max_abs_weight.detach(),
            "max_abs_weight_mu": terms_mu["max_abs_weight"].detach(),
            "weight_concentration": weight_concentration.detach(),
            "weight_concentration_mu": terms_mu["weight_concentration"].detach(),
            "S_real_gap": torch.abs(S_real - S_real_mu).detach(),
            "turnover_gap": torch.abs(turnover_sample - turnover_mu).detach(),
            "cash_gap": torch.abs(cash_sample - cash_mu).detach(),
            "s_gap": torch.abs(s - s_mu).detach(),
            "reward_env_gap": torch.abs(r_env - terms_mu["reward_env"]).detach(),
            "log_term_gap": torch.abs(info["log_term"] - terms_mu["log_term"]).detach(),
            "gross_return_gap": torch.abs(gross_return - terms_mu["gross_return"]).detach(),
            "done": next_state.done.detach(),
            "log_term": info["log_term"].detach(),
            "cost_total_rate": info["cost_total_rate"].detach(),
            "c_impact": info["c_impact"].detach(),
            "pen_cash": info["pen_cash"].detach(),
            "pen_dd": info["pen_dd"].detach(),
            "pen_turnover": info["pen_turnover"].detach(),
            "cash_age": info["cash_age"].detach(),
            "turnover": turnover_sample.detach(),
            "drawdown": info["drawdown"].detach(),
            "W_peak": info["W_peak"].detach(),
            "liquidity_clip_fraction": info["liquidity_clip_fraction"].detach(),
            "liquidity_max_participation": info["liquidity_max_participation"].detach(),
            "sigma_a": sigma_a.detach(),
        })
        state = next_state

    # bootstrap V(s_T)
    xT, zT = build_xz(state)
    hT = build_h_from_xz(xT, zT, patchtst)
    _, _, vT = policy(hT)
    buffer.compute_gae(cfg.gamma, cfg.gae_lambda, vT.detach())

    env.state = state
    return buffer, weights_log


def ppo_update(
    policy: ActorCritic,
    patchtst: PatchTST,
    opt: torch.optim.Optimizer,
    buf: RolloutBuffer,
    cfg: Config,
) -> Dict[str, float]:
    loss_pi_total = 0.0
    loss_v_total = 0.0
    entropy_total = 0.0
    approx_kl_total = 0.0
    clip_fraction_total = 0.0
    explained_var_total = 0.0
    kl_early_stop_count = 0
    n_batches = 0

    policy.train()
    patchtst.train()

    for _ in range(cfg.ppo_epochs):
        for mb in buf.iter_minibatches(cfg.minibatch_size):
            x = mb["x"]
            z = mb["z"]
            a = mb["a"]
            old_logp = mb["logp"]
            adv = mb["adv"]
            ret = mb["ret"]

            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            h = build_h_from_xz(x, z, patchtst)
            mu_a, sigma_a, v = policy(h)

            logp = gaussian_logprob(a, mu_a, sigma_a)
            log_ratio = logp - old_logp
            ratio = torch.exp(log_ratio)

            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
            loss_pi = -torch.min(surr1, surr2).mean()

            ent = gaussian_entropy(sigma_a).sum(-1, keepdim=True)
            loss_pi = loss_pi - cfg.ent_coef * ent.mean()

            loss_v = cfg.vf_coef * ((v - ret) ** 2).mean()

            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_fraction = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()
            ret_var = torch.var(ret)
            explained_var = 1.0 - torch.var(ret - v) / (ret_var + 1e-8)

            loss = loss_pi + loss_v

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + list(patchtst.parameters()), 1.0)
            opt.step()

            loss_pi_total += float(loss_pi.detach().cpu())
            loss_v_total += float(loss_v.detach().cpu())
            entropy_total += float(ent.mean().detach().cpu())
            approx_kl_total += float(approx_kl.detach().cpu())
            clip_fraction_total += float(clip_fraction.detach().cpu())
            explained_var_total += float(explained_var.detach().cpu())
            n_batches += 1

            if cfg.target_kl > 0.0 and float(approx_kl.detach().cpu()) > cfg.target_kl:
                kl_early_stop_count += 1
                break

        if kl_early_stop_count:
            break

    n_batches = max(n_batches, 1)
    return {
        "loss_pi": loss_pi_total / n_batches,
        "loss_v": loss_v_total / n_batches,
        "policy_entropy": entropy_total / n_batches,
        "approx_kl": approx_kl_total / n_batches,
        "clip_fraction": clip_fraction_total / n_batches,
        "value_explained_var": explained_var_total / n_batches,
        "kl_early_stop_count": float(kl_early_stop_count),
    }

class EarlyStopper:
    def __init__(self, patience: int, sigma_th: float, turn_th: float, cost_ratio_th: float, cash_ratio_th: float):
        self.patience = patience
        self.bad = 0
        self.sigma_th = sigma_th
        self.turn_th = turn_th
        self.cost_ratio_th = cost_ratio_th
        self.cash_ratio_th = cash_ratio_th

    def update(self, logs: Dict[str, float]) -> bool:
        cond_sigma = logs["sigma_stat"] <= self.sigma_th
        cond_turn = logs["turnover_mean"] <= self.turn_th
        cond_cost_dom = logs["cost_total_rate_mean"] >= self.cost_ratio_th * (abs(logs["log_term_mean"]) + EPS)
        cond_cash_dom = logs["pen_cash_mean"] >= self.cash_ratio_th * (abs(logs["log_term_mean"]) + EPS)
        if cond_sigma or cond_turn or cond_cost_dom or cond_cash_dom:
            self.bad += 1
        else:
            self.bad = 0
        return self.bad >= self.patience
