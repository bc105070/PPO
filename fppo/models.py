from __future__ import annotations

from typing import Iterable, List, Tuple

import torch
from torch import nn

from .config import Config
from .utils import gaussian_entropy, gaussian_logprob


class MLP(nn.Module):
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
        return self.net(x)


class PositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, dim: int):
        super().__init__()
        self.embed = nn.Embedding(max_len, dim)

    def forward(self, n_tokens: int) -> torch.Tensor:
        idx = torch.arange(n_tokens, device=self.embed.weight.device)
        return self.embed(idx)[None, :, :]


class PatchTST(nn.Module):
    def __init__(self, D_MODEL: int, PATCH_LEN: int, N_HEADS: int, N_LAYERS: int):
        super().__init__()
        self.patch_len = PATCH_LEN
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=4 * D_MODEL, dropout=0.0, batch_first=True
        )
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=N_LAYERS)
        # Infer input feature dim on first forward: proj maps (PATCH_LEN * F) -> D_MODEL
        self.proj = nn.LazyLinear(D_MODEL)
        self.pos = PositionalEmbedding(max_len=512, dim=D_MODEL)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, F]
        B, L, F = x.shape
        n_patches = L // self.patch_len
        x = x[:, : n_patches * self.patch_len, :]
        patches = x.view(B, n_patches, self.patch_len, F)
        patches = patches.reshape(B, n_patches, self.patch_len * F)
        tok = self.proj(patches) + self.pos(n_patches)
        y = self.enc(tok)
        return y.mean(dim=1)


class AssetScorer(nn.Module):
    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LazyLinear(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        # x: [B, L, N*F], z: [B, 3N+5]
        batch_size, _, flattened_dim = x.shape
        z_dim = z.shape[-1]
        n_assets = int((z_dim - 5) // 3)
        if n_assets <= 0 or flattened_dim % n_assets != 0:
            raise ValueError(f"Could not infer per-asset features from x={x.shape} and z={z.shape}.")
        feat_dim = flattened_dim // n_assets
        x_assets = x.view(batch_size, x.shape[1], n_assets, feat_dim)
        last_feat = x_assets[:, -1]
        mean_feat = x_assets.mean(dim=1)
        w_prev_risk = z[:, :n_assets].unsqueeze(-1)
        scorer_in = torch.cat([last_feat, mean_feat, w_prev_risk], dim=-1)
        return self.mlp(scorer_in).squeeze(-1)


class ActorCritic(nn.Module):
    def __init__(self, H: int, D: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.pi = MLP(H, hidden=[256, 256], out_dim=2 * D)
        self.v = MLP(H, hidden=[256, 256], out_dim=1)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.pi(h)
        mu_a, log_sigma_a = out.chunk(2, dim=-1)
        sigma_a = torch.clamp(torch.exp(log_sigma_a), self.cfg.sigma_min, self.cfg.sigma_max)
        v = self.v(h)
        return mu_a, sigma_a, v

    def sample(self, mu_a: torch.Tensor, sigma_a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eps = torch.randn_like(mu_a)
        a = mu_a + sigma_a * eps
        logp = gaussian_logprob(a, mu_a, sigma_a)
        ent = gaussian_entropy(sigma_a).sum(-1, keepdim=True)
        return a, logp, ent
