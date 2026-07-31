from __future__ import annotations

"""Neural building blocks for market encoding, asset scoring, and PPO control.

The main decision path is::

    past market window [B, L, N*F] -> PatchTST [B, D_MODEL]
    + account state                         -> combined state h [B, H]
                                             -> ActorCritic
                                             -> Gaussian action knobs + value

``B`` is the number of parallel environments/batch items, ``L`` the number of
historical dates, ``N`` the number of assets, and ``F`` the features per asset.
All tensors describe information available *before* the current trade; order
execution and next-period returns remain the responsibility of ``env.py``.
"""

from math import sqrt
from typing import Iterable, List, Literal, Tuple

import torch
from torch import nn

from .config import Config
from .utils import gaussian_entropy, gaussian_logprob


class MLP(nn.Module):
    """Build a fully connected ReLU network from a list of hidden widths.

    Example: ``MLP(10, [32, 16], 3)`` implements
    ``10 -> Linear(32) -> ReLU -> Linear(16) -> ReLU -> Linear(3)``.  There is
    intentionally no output activation: the caller decides whether outputs are
    unconstrained actions, a value estimate, or scores.
    """
    def __init__(self, in_dim: int, hidden: Iterable[int], out_dim: int):
        super().__init__()
        layers: List[nn.Module] = []
        last = in_dim
        for h in hidden:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            last = h
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply all linear/ReLU layers; preserves every leading batch axis.

        For input ``[B, 10]`` in the example above, output is ``[B, 3]``.
        PyTorch's Linear also permits extra leading dimensions, e.g.
        ``[B, N, 10] -> [B, N, 3]``.
        """
        return self.net(x)


class PositionalEmbedding(nn.Module):
    """Learn one vector per patch position so the Transformer knows order.

    Self-attention alone treats tokens as a set: without position embeddings,
    swapping an early patch with a late patch would look identical.  For eight
    patches this module returns shape ``[1, 8, dim]``; its leading size-one
    axis broadcasts the same time-position vectors to every batch item.
    """
    def __init__(self, max_len: int, dim: int):
        super().__init__()
        self.embed = nn.Embedding(max_len, dim)

    def forward(self, n_tokens: int) -> torch.Tensor:
        """Return embeddings for chronological positions ``0..n_tokens-1``.

        Example: with ``n_tokens=3``, position 0 represents the earliest patch
        in the supplied historical window and position 2 the latest patch.
        """
        idx = torch.arange(n_tokens, device=self.embed.weight.device)
        return self.embed(idx)[None, :, :]


class PatchTST(nn.Module):
    """Encode a historical market window as one fixed-width regime embedding.

    The encoder splits the *past-only* window into non-overlapping temporal
    patches, projects each patch to a token, and contextualizes the tokens with
    a Transformer.  Pooling then creates the market-state representation used
    by PPO; it never consumes the return that will settle the current action.
    """
    def __init__(
        self,
        D_MODEL: int,
        PATCH_LEN: int,
        N_HEADS: int,
        N_LAYERS: int,
        pooling: Literal["mean", "attention"] = "mean",
        market_window_norm: Literal["none", "per_window"] = "none",
    ):
        """Configure a temporal-patch Transformer market encoder.

        ``D_MODEL`` is the token/embedding width, ``PATCH_LEN`` is dates per
        token, and ``N_HEADS``/``N_LAYERS`` set Transformer capacity.  Example:
        with ``L=32``, ``PATCH_LEN=4``, and a flattened 20-assets x 10-features
        market row, the encoder sees 8 chronological tokens, each initially
        containing ``4 * 200 = 800`` numbers.

        ``market_window_norm='per_window'`` is M2: it standardizes a feature
        using only the L rows in its own decision window.  ``pooling='mean'``
        is the baseline; attention pooling is an ablation that learns which
        patches deserve more weight.
        """
        super().__init__()
        if pooling not in {"mean", "attention"}:
            raise ValueError(f"Unsupported PatchTST pooling: {pooling}")
        self.patch_len = PATCH_LEN
        self.pooling = pooling
        if market_window_norm not in {"none", "per_window"}:
            raise ValueError("market_window_norm must be 'none' or 'per_window'.")
        self.market_window_norm = market_window_norm
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=4 * D_MODEL, dropout=0.0, batch_first=True
        )
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=N_LAYERS)

        self.proj = nn.LazyLinear(D_MODEL)
        self.pos = PositionalEmbedding(max_len=512, dim=D_MODEL)

        self.pool_query = (
            nn.Parameter(torch.zeros(D_MODEL)) if pooling == "attention" else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a past-only market window into one embedding per batch item.

        Input is ``x: [B, L, F]``.  Here F is already flattened across assets,
        e.g. 20 assets * 10 features = 200.  With B=8, L=32, PATCH_LEN=4 and
        D_MODEL=128, the principal shape changes are::

            [8, 32, 200] -> [8, 8, 4, 200] -> [8, 8, 800]
            -> [8, 8, 128] -> Transformer -> pooled [8, 128]

        The caller must ensure the L rows are historical observations ending at
        t-1.  This method transforms such observations; it does not itself
        decide which calendar rows are safe to supply.
        """
        # x: [B, L, F]
        B, L, F = x.shape
        if self.market_window_norm == "per_window":

            mean = x.mean(dim=1, keepdim=True)
            std = x.std(dim=1, keepdim=True, unbiased=False)
            x = (x - mean) / torch.clamp(std, min=1e-6)

        n_patches = L // self.patch_len
        x = x[:, : n_patches * self.patch_len, :]
        # First group adjacent dates, then flatten each patch's time and feature
        # axes.  A patch is a short multivariate market "sentence" for the
        # Transformer to compare against other periods in the same window.
        patches = x.view(B, n_patches, self.patch_len, F)
        patches = patches.reshape(B, n_patches, self.patch_len * F)
        # Add chronological position after projection: token 0 is oldest,
        # token n_patches-1 is most recent.  Transformer output remains
        # [B, n_patches, D_MODEL].
        tok = self.proj(patches) + self.pos(n_patches)
        y = self.enc(tok)
        if self.pooling == "attention":
            assert self.pool_query is not None
            # One learned query scores each patch.  softmax across dim=1 makes
            # weights sum to one per sample.  If recent patch scores dominate,
            # the resulting market embedding emphasizes recent market regime.
            scores = torch.matmul(y, self.pool_query) / sqrt(y.shape[-1])
            weights = torch.softmax(scores, dim=1).unsqueeze(-1)
            return torch.sum(weights * y, dim=1)
        # Baseline M0/M2 pooling: each patch contributes equally.  With eight
        # patch embeddings y_0...y_7, return (y_0 + ... + y_7) / 8.
        return y.mean(dim=1)


class AssetScorer(nn.Module):
    """Produce one learned score per asset from recent market/account state.

    This module is used only in ``selection_score_mode='learned'`` or hybrid
    residual mode.  It does not pick final weights itself: its N scores may
    bias/mask the PPO actor's long-side logits downstream.
    """
    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LazyLinear(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Return scorer outputs with shape ``[B, N]``.

        ``x`` has flattened asset features ``[B, L, N*F]``; ``z`` is account
        state ``[B, 3N+5]`` whose first N entries are previous risky weights.
        Example: if N=20 and F=10, x is ``[B, L, 200]`` and one score is made
        for each of the 20 assets.

        Every asset receives the same MLP, but different inputs: its latest
        feature vector, its average feature vector over L dates, and its own
        previous risky holding.  Shared weights make scores comparable across
        assets and avoid learning a separate unconstrained network per ticker.
        """
        # x: [B, L, N*F], z: [B, 3N+5]
        batch_size, _, flattened_dim = x.shape
        z_dim = z.shape[-1]
        n_assets = int((z_dim - 5) // 3)
        if n_assets <= 0 or flattened_dim % n_assets != 0:
            raise ValueError(f"Could not infer per-asset features from x={x.shape} and z={z.shape}.")
        feat_dim = flattened_dim // n_assets
        # Undo the flattened asset axis: [B,L,N*F] -> [B,L,N,F].  ``last_feat``
        # describes the latest historical date, while ``mean_feat`` gives a
        # coarser L-day summary.  No future feature row is introduced here.
        x_assets = x.view(batch_size, x.shape[1], n_assets, feat_dim)
        last_feat = x_assets[:, -1]
        mean_feat = x_assets.mean(dim=1)
        w_prev_risk = z[:, :n_assets].unsqueeze(-1)
        scorer_in = torch.cat([last_feat, mean_feat, w_prev_risk], dim=-1)
        return self.mlp(scorer_in).squeeze(-1)


class MarketAuxHeads(nn.Module):
    """M3 training-only predictions that supervise the market embedding.

    The three predictions are future market return, log volatility, and Fisher
    transformed correlation.  Their losses may encourage the PatchTST state to
    retain regime information, but these heads are not used to choose actions
    at evaluation time.
    """

    def __init__(self, d_model: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        """Map ``[B, D_MODEL]`` embeddings to three ``[B, 3]`` auxiliary values.

        Example output ``[0.01, -3.2, 0.7]`` means predicted future market
        return 1%, predicted log-volatility -3.2, and a Fisher-space correlation
        target 0.7.  These are training targets, not observable policy inputs.
        """
        # Columns: forward market return, log volatility, Fisher correlation.
        return self.net(embedding)


class ActorCritic(nn.Module):
    """Gaussian PPO actor and scalar critic operating on one encoded state.

    ``H`` is total state width after concatenating the PatchTST market embedding
    and account variables; ``D`` is the number of unconstrained action knobs.
    The actor has 2D outputs because each knob needs a Gaussian mean and scale;
    the critic returns one estimated expected future return/value per state.
    """
    def __init__(self, H: int, D: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.pi = MLP(H, hidden=[256, 256], out_dim=2 * D)
        self.v = MLP(H, hidden=[256, 256], out_dim=1)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return Gaussian mean, bounded standard deviation, and value estimate.

        For ``h: [B, H]`` and D=42, actor output is ``[B, 84]``.  It is split
        into ``mu_a`` and ``log_sigma_a``, each ``[B, 42]``.  Exponentiating
        guarantees positive standard deviation; clipping keeps exploration from
        collapsing to zero or becoming implausibly noisy.  ``v: [B, 1]`` is the
        critic's estimate used for PPO advantage calculation.
        """
        # The actor predicts a mean and log-scale for every unconstrained action knob.
        out = self.pi(h)
        mu_a, log_sigma_a = out.chunk(2, dim=-1)
        sigma_a = torch.clamp(torch.exp(log_sigma_a), self.cfg.sigma_min, self.cfg.sigma_max)
        v = self.v(h)
        return mu_a, sigma_a, v

    def sample(self, mu_a: torch.Tensor, sigma_a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions and return their log-probability and entropy bonus.

        Reparameterized sampling uses ``a = mu + sigma * eps`` where
        ``eps ~ Normal(0, 1)``.  Example: mu=0.3, sigma=0.2, eps=-1.5 gives
        a=0.0.  ``logp`` records how probable the sampled action was under the
        old policy, which PPO later needs for its probability-ratio objective;
        entropy rewards maintaining useful exploration during training.
        """
        eps = torch.randn_like(mu_a)
        a = mu_a + sigma_a * eps
        logp = gaussian_logprob(a, mu_a, sigma_a)
        ent = gaussian_entropy(sigma_a).sum(-1, keepdim=True)
        return a, logp, ent
