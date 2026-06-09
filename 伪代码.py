# ===========================================
# PatchTST-PPO (POMDP) + Gaussian + QP Projection
# Reward: log growth - adaptive DD penalty (log-term EMA scale)
# No transaction cost
# Logs + Early Stop on collapse
# ===========================================

# ---------- Hyperparams ----------
N_ASSETS    = N
WIN_LEN     = L
PATCH_LEN   = P
D_MODEL     = d
N_HEADS     = h
N_LAYERS    = m

GAMMA       = 0.99
LAMBDA_GAE  = 0.95
CLIP_EPS    = 0.2
ENT_COEF    = c_ent
VF_COEF     = c_v
SIGMA_MIN   = 0.05
SIGMA_MAX   = 1.00
EPS         = 1e-8

# constraints (short allowed)
LOWER = l_vec               # (N,)
UPPER = u_vec               # (N,)
L_MAX = Lmax                # scalar, L1 cap

# drawdown penalty
DD_MAX  = dd_max
BETA_0, BETA_1 = beta0, beta1     # annealing endpoints
BETA_WARMUP_ITERS = K_beta        # annealing horizon
S_ALPHA = alpha_s                 # EMA smoothing
S_MIN   = s_min                   # scale floor
LAM_0, LAM_1 = lam0, lam1         # proj-reg annealing endpoints
LAM_WARMUP_ITERS = K_lam

# early stop thresholds
SIGMA_COLLAPSE_TH = sigma_th      # e.g. SIGMA_MIN + 1e-3
TURN_COLLAPSE_TH  = turn_th       # e.g. 1e-4
PEN_DOMINATE_TH   = pen_ratio_th  # e.g. 1.5
PATIENCE          = patience_iters


# ===========================================
# 1) Feature + Internal -> h_t
# ===========================================

def build_market_features(mkt_window, feature_spec):
    # mkt_window: [B, L, N, RAW]
    # returns x:  [B, L, F]  (F adaptive from feature_spec)
    x = featurize_all_assets(mkt_window, feature_spec)  # must be stable + vectorized
    return x

def build_internal_features(w_prev, W_prev, DD_prev, S_prev, turn_prev):
    # w_prev: [B,N], others: [B,1]
    z = concat([
        w_prev,
        log(W_prev + EPS),
        DD_prev,
        S_prev,
        turn_prev
    ], axis=-1)  # [B,Z]
    return z

def build_ht(state, patchtst, feature_spec):
    x = build_market_features(state.mkt_window, feature_spec)  # [B,L,F]
    e = patchtst(x)                                           # [B,E]
    z = build_internal_features(state.w_prev, state.W_prev, state.DD_prev, state.S_prev, state.turn_prev)  # [B,Z]
    h = concat([e, z], axis=-1)                                # [B,H]
    return h


# ===========================================
# 2) PatchTST
# ===========================================

class PatchTST:
    def __init__(self, F, D_MODEL, PATCH_LEN, N_HEADS, N_LAYERS):
        self.patch_len = PATCH_LEN
        self.proj = Linear(F * PATCH_LEN, D_MODEL)
        self.pos  = PositionalEmbedding(max_len=WIN_LEN // PATCH_LEN + 2, dim=D_MODEL)
        self.enc  = TransformerEncoder(D_MODEL, N_HEADS, N_LAYERS)
        self.pool = MeanPool()

    def __call__(self, x):
        # x: [B,L,F]
        patches = patchify(x, patch_len=self.patch_len)             # [B,Np,P,F]
        patches = reshape(patches, [B, Np, self.patch_len * F])     # [B,Np,P*F]
        tok = self.proj(patches) + self.pos(Np)                     # [B,Np,D]
        y = self.enc(tok)                                           # [B,Np,D]
        e = self.pool(y)                                            # [B,D]
        return e


# ===========================================
# 3) Actor-Critic (Gaussian)
# ===========================================

class ActorCritic:
    def __init__(self, H, N):
        self.pi = MLP(H, hidden=[256,256], out=2*N)   # mu, log_sigma
        self.v  = MLP(H, hidden=[256,256], out=1)

    def forward(self, h):
        out = self.pi(h)                              # [B,2N]
        mu, log_sigma = split(out, 2, axis=-1)        # [B,N],[B,N]
        sigma = clip(exp(log_sigma), SIGMA_MIN, SIGMA_MAX)
        v = self.v(h)                                 # [B,1]
        return mu, sigma, v

    def sample(self, mu, sigma):
        eps = normal_like(mu)
        a = mu + sigma * eps                          # w_raw
        logp = gaussian_logprob(a, mu, sigma)         # [B,1]
        ent  = gaussian_entropy(sigma)                # [B,1]
        return a, logp, ent


# ===========================================
# 4) QP projection + constraint hits
# ===========================================

def qp_project(w_raw):
    # w_raw: [B,N]
    # w = argmin ||w-w_raw||^2
    # s.t. 1^T w = 1, LOWER<=w<=UPPER, sum|w|<=L_MAX
    w, box_hit, l1_hit = batched_qp_projection_with_hits(
        w_raw,
        eq_A=ones([1,N_ASSETS]), eq_b=ones([1,1]),
        lower=LOWER, upper=UPPER,
        l1_cap=L_MAX
    )
    return w, box_hit, l1_hit


# ===========================================
# 5) Env step + reward (no cost) + logs fields
# ===========================================

def env_step(state, w_raw, iter_k):
    # 1) projection
    w_exec, box_hit, l1_hit = qp_project(w_raw)                     # [B,N], [B,1], [B,1]

    # 2) portfolio return (timing convention: apply previous weights to next returns)
    g = sum(state.w_prev * state.r_next, axis=-1, keepdims=True)    # [B,1]
    log_term = log(1.0 + g + EPS)                                   # [B,1]

    # 3) wealth & drawdown
    W = state.W_prev * (1.0 + g)                                    # [B,1]
    W_peak = maximum(state.W_peak, W)
    DD = (W_peak - W) / (W_peak + EPS)

    # 4) turnover (logged only)
    turnover = sum(abs(w_exec - state.w_prev), axis=-1, keepdims=True)

    # 5) adaptive scale S_t = max(Smin, EMA(|log_term|))
    S = maximum(S_MIN, (1.0 - S_ALPHA) * state.S_prev + S_ALPHA * abs(log_term))

    # 6) beta anneal
    beta = BETA_0 + (BETA_1 - BETA_0) * clip(iter_k / BETA_WARMUP_ITERS, 0.0, 1.0)

    # 7) drawdown penalty + reward
    dd_excess = relu(DD - DD_MAX)
    penalty = beta * dd_excess / (EPS + S)
    reward = log_term - penalty                                      # [B,1]

    # next state update (execution affects next step via w_prev/internal)
    next_state = state_update(
        state,
        w_prev=w_exec,
        W_prev=W,
        W_peak=W_peak,
        DD_prev=DD,
        S_prev=S,
        turn_prev=turnover
    )

    info = {
        "w_exec": w_exec,                        # optional
        "proj_dist": l2_norm(w_raw - w_exec, axis=-1, keepdims=True),   # ||w_raw-w_exec||
        "box_hit": box_hit,
        "l1_hit": l1_hit,
        "penalty": penalty,
        "log_term": log_term,
        "S": S,
        "turnover": turnover,
        "g": g,
        "DD": DD
    }
    return next_state, reward, info


# ===========================================
# 6) Rollout collection (vectorized)
# ===========================================

def collect_rollout(envs, policy, patchtst, feature_spec, T, iter_k):
    buf = Buffer()
    state = envs.reset()

    for t in range(T):
        h = build_ht(state, patchtst, feature_spec)         # [B,H]
        mu, sigma, v = policy.forward(h)
        w_raw, logp, ent = policy.sample(mu, sigma)

        next_state, r, info = env_step(state, w_raw, iter_k)

        buf.add({
            "h": h,
            "w_raw": w_raw,
            "logp": logp,
            "v": v,
            "r": r,
            "done": next_state.done,
            "mu": mu,
            "sigma": sigma,
            # logs (store or aggregate online)
            "proj_dist": info["proj_dist"],
            "box_hit": info["box_hit"],
            "l1_hit": info["l1_hit"],
            "penalty": info["penalty"],
            "log_term": info["log_term"],
            "S": info["S"],
            "turnover": info["turnover"]
        })

        state = next_state

    # bootstrap
    h_T = build_ht(state, patchtst, feature_spec)
    _, _, v_T = policy.forward(h_T)
    buf.compute_gae(gamma=GAMMA, lam=LAMBDA_GAE, v_boot=v_T)
    return buf


# ===========================================
# 7) PPO update + projection regularizer
# ===========================================

def anneal_lambda(iter_k):
    return LAM_0 + (LAM_1 - LAM_0) * clip(iter_k / LAM_WARMUP_ITERS, 0.0, 1.0)

def ppo_update(policy, opt, buf, K_epochs, batch_size, iter_k):
    lam_proj = anneal_lambda(iter_k)

    for epoch in range(K_epochs):
        for mb in buf.iter_minibatches(batch_size):
            h = mb["h"]                 # [Mb,H]
            a = mb["w_raw"]             # [Mb,N]
            old_logp = mb["logp"]       # [Mb,1]
            adv = mb["adv"]             # [Mb,1]
            ret = mb["ret"]             # [Mb,1]

            mu, sigma, v = policy.forward(h)
            logp = gaussian_logprob(a, mu, sigma)
            ratio = exp(logp - old_logp)

            surr1 = ratio * adv
            surr2 = clip(ratio, 1-CLIP_EPS, 1+CLIP_EPS) * adv
            loss_pi = -mean(min(surr1, surr2)) - ENT_COEF * mean(gaussian_entropy(sigma))

            loss_v = VF_COEF * mean((v - ret)**2)

            # projection regularizer: ||a - Pi(a)||^2
            a_proj, _, _ = qp_project(a)                 # [Mb,N]
            loss_proj = lam_proj * mean(sum((a - stop_grad(a_proj))**2, axis=-1, keepdims=True))

            loss = loss_pi + loss_v + loss_proj

            opt.zero_grad()
            loss.backward()
            opt.step()

    return {"lam_proj": lam_proj}


# ===========================================
# 8) Early stop on collapse (sigma->min, turnover->0, penalty dominates)
# ===========================================

class EarlyStopper:
    def __init__(self, patience):
        self.patience = patience
        self.bad = 0

    def update(self, logs):
        # logs: dict of aggregated scalars over last iteration
        sigma_med = logs["sigma_med"]
        turn_mean = logs["turn_mean"]
        pen_mean  = logs["pen_mean"]
        log_mean  = logs["log_abs_mean"]

        cond_sigma = (sigma_med <= SIGMA_COLLAPSE_TH)
        cond_turn  = (turn_mean <= TURN_COLLAPSE_TH)
        cond_pen   = (pen_mean >= PEN_DOMINATE_TH * (log_mean + EPS))

        if cond_sigma or cond_turn or cond_pen:
            self.bad += 1
        else:
            self.bad = 0

        return (self.bad >= self.patience)


# ===========================================
# 9) Training loop
# ===========================================

# load feature spec (F adaptive)
feature_spec = load_json("artifacts/feature_spec.json")
F = feature_spec["f_dim"]

patchtst = PatchTST(F=F, D_MODEL=D_MODEL, PATCH_LEN=PATCH_LEN, N_HEADS=N_HEADS, N_LAYERS=N_LAYERS)
policy   = ActorCritic(H=D_MODEL + Z, N=N_ASSETS)
opt      = Adam(policy.parameters(), lr=LR)

envs = VectorizedPortfolioEnv(B=B, N=N_ASSETS, constraints=(LOWER,UPPER,L_MAX))

stopper = EarlyStopper(PATIENCE)

for iter_k in range(MAX_ITERS):
    buf = collect_rollout(envs, policy, patchtst, feature_spec, T=ROLLOUT_LEN, iter_k=iter_k)

    # aggregate mandatory logs for this iteration
    logs = {
        "proj_dist_mean": mean(buf["proj_dist"]),
        "box_hit_mean": mean(buf["box_hit"]),
        "l1_hit_mean": mean(buf["l1_hit"]),
        "pen_mean": mean(buf["penalty"]),
        "log_abs_mean": mean(abs(buf["log_term"])),
        "S_mean": mean(buf["S"]),
        "sigma_med": median(buf["sigma"]),
        "turn_mean": mean(buf["turnover"])
    }
    write_logs(logs, iter_k)

    # early stop check
    if stopper.update(logs):
        break

    # PPO update
    upd_metrics = ppo_update(policy, opt, buf, K_epochs=E, batch_size=MB, iter_k=iter_k)
    write_logs(upd_metrics, iter_k)
