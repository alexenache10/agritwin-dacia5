import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoder(nn.Module):
    def __init__(self, d_model: int, max_doy: int = 366):
        super(PositionalEncoder, self).__init__()
        self.d_model = d_model
        inv_freq = 1.0 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, doys: torch.Tensor) -> torch.Tensor:
        sin_inp = torch.einsum("bi,j->bij", doys, self.inv_freq)
        emb = torch.cat((sin_inp.sin(), sin_inp.cos()), dim=-1)
        return emb


class LTAE(nn.Module):
    def __init__(
        self,
        in_channels: int = 14,
        num_classes: int = 10,
        d_model: int = 64,
        n_heads: int = 4,
        d_k: int = 16,
        mlp_hidden: int = 64,
        dropout: float = 0.2,
    ):
        super(LTAE, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k

        self.in_proj = nn.Sequential(
            nn.Linear(in_channels, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.pe = PositionalEncoder(d_model)

        self.to_k = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.to_v = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.master_query = nn.Parameter(torch.randn(n_heads, d_k))

        self.classifier = nn.Sequential(
            nn.Linear(n_heads * d_k, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor, doys: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape

        x_flat = x.view(b * t, c)
        x_proj = self.in_proj(x_flat)
        x_proj = x_proj.view(b, t, self.d_model)

        pos_emb = self.pe(doys)
        h = x_proj + pos_emb

        k = self.to_k(h).view(b, t, self.n_heads, self.d_k)
        v = self.to_v(h).view(b, t, self.n_heads, self.d_k)

        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        q = self.master_query.unsqueeze(0).unsqueeze(2)

        attn_scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_k)
        attn_scores = attn_scores.squeeze(2)

        mask_expanded = mask.unsqueeze(1).expand(-1, self.n_heads, -1)
        attn_scores = attn_scores.masked_fill(~mask_expanded, -1e9)

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

        out = torch.matmul(attn_weights.unsqueeze(2), v).squeeze(2)
        out = out.view(b, self.n_heads * self.d_k)

        logits = self.classifier(out)
        return logits