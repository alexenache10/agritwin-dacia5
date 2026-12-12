import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierDOYEncoder(nn.Module):
    """Low-harmonic Fourier positional encoding anchored to the annual cycle."""

    def __init__(self, d_model: int, num_harmonics: int = 6):
        super().__init__()
        freqs = torch.arange(1, num_harmonics + 1, dtype=torch.float32) * (2.0 * math.pi / 365.25)
        self.register_buffer("freqs", freqs)
        self.proj = nn.Sequential(
            nn.Linear(num_harmonics * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, doys: torch.Tensor) -> torch.Tensor:
        angles = doys.unsqueeze(-1) * self.freqs
        fourier = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        return self.proj(fourier)


class ModalityTransformerEncoder(nn.Module):
    """Single-stream temporal self-attention block for a sensor modality."""

    def __init__(self, in_channels: int, d_model: int, n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_channels, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.attn = nn.MultiheadAttention(d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.proj(x) + pos
        attn_out, _ = self.attn(h, h, h, key_padding_mask=~mask)
        h = self.norm1(h + attn_out)
        h = self.norm2(h + self.mlp(h))
        return h * mask.unsqueeze(-1).float()


class CrossModalAttention(nn.Module):
    """Bidirectional cross-attention aligning SAR (S1) and optical (S2) streams."""

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_s1 = nn.Linear(d_model, d_model, bias=False)
        self.k_s2 = nn.Linear(d_model, d_model, bias=False)
        self.v_s2 = nn.Linear(d_model, d_model, bias=False)

        self.q_s2 = nn.Linear(d_model, d_model, bias=False)
        self.k_s1 = nn.Linear(d_model, d_model, bias=False)
        self.v_s1 = nn.Linear(d_model, d_model, bias=False)

        self.out_s1 = nn.Linear(d_model, d_model)
        self.out_s2 = nn.Linear(d_model, d_model)
        self.norm_s1 = nn.LayerNorm(d_model)
        self.norm_s2 = nn.LayerNorm(d_model)

    def forward(
        self, h_s1: torch.Tensor, h_s2: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = h_s1.shape
        mask_expanded = mask.unsqueeze(1).unsqueeze(2).expand(-1, self.n_heads, t, -1)

        q1 = self.q_s1(h_s1).view(b, t, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        k2 = self.k_s2(h_s2).view(b, t, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        v2 = self.v_s2(h_s2).view(b, t, self.n_heads, self.d_k).permute(0, 2, 1, 3)

        scores1 = torch.matmul(q1, k2.transpose(-1, -2)) / math.sqrt(self.d_k)
        scores1 = scores1.masked_fill(~mask_expanded, -1e9)
        attn1 = torch.nan_to_num(F.softmax(scores1, dim=-1), nan=0.0)
        ctx1 = torch.matmul(attn1, v2).permute(0, 2, 1, 3).reshape(b, t, self.d_model)
        h_s1 = self.norm_s1(h_s1 + self.out_s1(ctx1))

        q2 = self.q_s2(h_s2).view(b, t, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        k1 = self.k_s1(h_s1).view(b, t, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        v1 = self.v_s1(h_s1).view(b, t, self.n_heads, self.d_k).permute(0, 2, 1, 3)

        scores2 = torch.matmul(q2, k1.transpose(-1, -2)) / math.sqrt(self.d_k)
        scores2 = scores2.masked_fill(~mask_expanded, -1e9)
        attn2 = torch.nan_to_num(F.softmax(scores2, dim=-1), nan=0.0)
        ctx2 = torch.matmul(attn2, v1).permute(0, 2, 1, 3).reshape(b, t, self.d_model)
        h_s2 = self.norm_s2(h_s2 + self.out_s2(ctx2))

        return h_s1, h_s2


class LTAE(nn.Module):
    """Cross-modal Multi-Query L-TAE with optional ablation switches."""

    def __init__(
        self,
        in_channels: int = 8,
        num_classes: int = 10,
        d_model: int = 64,
        n_heads: int = 4,
        n_queries: int = 4,
        d_k: int = 16,
        dropout: float = 0.20,
        modality: str = "s1_s2",
        fusion_mode: str = "xmodal",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_queries = n_queries
        self.d_k = d_k
        self.modality = modality
        self.fusion_mode = fusion_mode

        self.pe = FourierDOYEncoder(d_model, num_harmonics=6)

        if modality == "s1_s2" and fusion_mode == "xmodal":
            self.s1_enc = ModalityTransformerEncoder(3, d_model, n_heads=n_heads, dropout=dropout)
            self.s2_enc = ModalityTransformerEncoder(5, d_model, n_heads=n_heads, dropout=dropout)
            self.cross_modal = CrossModalAttention(d_model, n_heads=n_heads)
            self.gate = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.Sigmoid(),
            )
            self.fuse_proj = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            # Single-stream path for S1-only, S2-only, or early concatenation ablations
            self.single_enc = ModalityTransformerEncoder(in_channels, d_model, n_heads=n_heads, dropout=dropout)

        # Latent denoising head used only as a training-time regularizer
        self.denoiser = nn.Sequential(
            nn.Linear(d_model + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.to_k = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.to_v = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.master_queries = nn.Parameter(torch.randn(n_queries, n_heads, d_k) * 0.02)

        pooled_dim = (n_queries * n_heads * d_k) + (3 * d_model)
        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.cos_scale = 16.0
        self.classifier_weight = nn.Parameter(torch.randn(num_classes, d_model))
        nn.init.kaiming_uniform_(self.classifier_weight, a=math.sqrt(5))

    def _encode_sequence(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        mask: torch.Tensor,
        s2_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).float()

        if self.modality == "s1_s2" and self.fusion_mode == "xmodal":
            h_s1 = self.s1_enc(x[..., :3], pos, mask)
            h_s2 = self.s2_enc(x[..., 3:], pos, mask)
            if s2_mask is not None:
                h_s2 = h_s2 * s2_mask.unsqueeze(-1).float()
            h_s1, h_s2 = self.cross_modal(h_s1, h_s2, mask)
            g = self.gate(torch.cat([h_s1, h_s2], dim=-1))
            return self.fuse_proj(torch.cat([h_s1, h_s2 * g], dim=-1)) * mask_f

        x_in = x
        if self.modality == "s1_s2" and s2_mask is not None:
            x_in = torch.cat([x[..., :3], x[..., 3:] * s2_mask.unsqueeze(-1).float()], dim=-1)
        return self.single_enc(x_in, pos, mask)

    def extract_features(
        self,
        x: torch.Tensor,
        doys: torch.Tensor,
        mask: torch.Tensor,
        s2_mask: Optional[torch.Tensor] = None,
        return_diff_loss: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        b, t, _ = x.shape
        mask_f = mask.unsqueeze(-1).float()
        pos = self.pe(doys)

        h_fused = self._encode_sequence(x, pos, mask, s2_mask=s2_mask)

        diff_loss = torch.tensor(0.0, device=x.device)
        if return_diff_loss and self.training:
            sigma = torch.rand(b, 1, 1, device=x.device) * 0.25 + 0.05
            eps = torch.randn_like(h_fused)
            noisy_h = (h_fused + sigma * eps) * mask_f
            sigma_expanded = sigma.expand(b, t, 1)
            pred_eps = self.denoiser(torch.cat([noisy_h, sigma_expanded], dim=-1)) * mask_f
            diff_loss = F.mse_loss(pred_eps, eps * mask_f)

        # Multi-query master temporal attention
        h_pos = h_fused + pos
        k = self.to_k(h_pos).view(b, t, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        v = self.to_v(h_fused).view(b, t, self.n_heads, self.d_k).permute(0, 2, 1, 3)

        q = self.master_queries.permute(1, 0, 2).unsqueeze(0).expand(b, -1, -1, -1)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_k)
        mask_expanded = mask.unsqueeze(1).unsqueeze(2).expand(-1, self.n_heads, self.n_queries, -1)
        scores = scores.masked_fill(~mask_expanded, -1e9)
        attn_weights = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
        attn_out = torch.matmul(attn_weights, v).permute(0, 2, 1, 3).reshape(b, self.n_queries * self.n_heads * self.d_k)

        # Masked multi-statistic pooling for temporal shift robustness
        lengths = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (h_fused * mask_f).sum(dim=1) / lengths
        var_pool = (((h_fused - mean_pool.unsqueeze(1)) ** 2) * mask_f).sum(dim=1) / lengths
        std_pool = torch.sqrt(var_pool + 1e-6)
        max_pool = h_fused.masked_fill(~mask.unsqueeze(-1), -1e9).max(dim=1).values

        feats = self.classifier(torch.cat([attn_out, mean_pool, max_pool, std_pool], dim=-1))
        norm_feats = F.normalize(feats, p=2, dim=-1)
        norm_weights = F.normalize(self.classifier_weight, p=2, dim=-1)
        logits = self.cos_scale * torch.matmul(norm_feats, norm_weights.t())

        if return_diff_loss:
            return logits, diff_loss
        return logits

    def forward(
        self,
        x: torch.Tensor,
        doys: torch.Tensor,
        mask: torch.Tensor,
        s2_mask: Optional[torch.Tensor] = None,
        return_diff_loss: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        return self.extract_features(x, doys, mask, s2_mask=s2_mask, return_diff_loss=return_diff_loss)