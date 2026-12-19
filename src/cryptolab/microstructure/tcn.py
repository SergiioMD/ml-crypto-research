"""Temporal convolutional network with squeeze-excitation and attention pooling."""

import torch
import torch.nn as nn
import torch.nn.functional as F


# Feature mixer (per timestep MLP)
class FeatureMixer(nn.Module):
    def __init__(self, in_dim, hidden, dropout=0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )

    def forward(self, x):
        # x: (B, T, F)
        return self.net(x)  # (B, T, hidden)


# Causal dilated convolution with a gated linear unit and a residual connection
class TCNBlockGLU(nn.Module):
    def __init__(self, channels, kernel=3, dilation=1, dropout=0.15):
        super().__init__()
        padding = (kernel - 1) * dilation
        conv = nn.Conv1d(
            channels, channels * 2, kernel_size=kernel, padding=padding, dilation=dilation
        )
        self.conv = nn.utils.weight_norm(conv)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        # x: (B, C, T)
        h = self.conv(x)
        pad = self.conv.padding[0]
        if pad:
            h = h[:, :, :-pad]
        A, B = h.chunk(2, dim=1)
        h = A * torch.sigmoid(B)
        h = h.transpose(1, 2)  # (B, T, C)
        h = self.norm(h)
        h = F.gelu(h)
        h = self.dropout(h)
        return x + h.transpose(1, 2)  # (B, C, T)


# Squeeze-Excite on channels (works on (B,C,T))
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)  # across time -> (B,C,1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 8)),
            nn.GELU(),
            nn.Linear(max(channels // reduction, 8), channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (B, C, T)
        s = self.pool(x).squeeze(-1)  # (B, C)
        w = self.fc(s).unsqueeze(-1)  # (B, C, 1)
        return x * w  # broadcast (B, C, T)


# TCN blocks, optional squeeze-excitation, attention pooling with a learned query token
class TCNv4Pro(nn.Module):
    def __init__(
        self,
        feat_dim,
        hidden=512,
        layers=4,
        kernel=3,
        dropout=0.15,
        proj_dropout=0.05,
        seq_len=30,
        mixer_dropout=0.05,
        attn_heads=8,
        use_se=True,
    ):
        super().__init__()
        self.hidden = hidden
        self.use_se = use_se

        # input normalization and mixer
        self.input_norm = nn.LayerNorm(feat_dim)
        self.mix = FeatureMixer(feat_dim, hidden, dropout=mixer_dropout)

        # positional embedding
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, hidden) * 0.01)

        # projection to conv channels
        self.input_proj = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1), nn.Dropout(proj_dropout)
        )

        # stacked TCN blocks
        blocks = []
        dilation = 1
        for _ in range(layers):
            blocks.append(TCNBlockGLU(hidden, kernel=kernel, dilation=dilation, dropout=dropout))
            dilation *= 2
        self.tcn = nn.Sequential(*blocks)

        # optional SE
        if self.use_se:
            self.se = SEBlock(hidden, reduction=8)
        else:
            self.se = None

        # global cls token + multihead attention for pooling
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden) * 0.01)
        self.attn = nn.MultiheadAttention(embed_dim=hidden, num_heads=attn_heads, batch_first=True)

        # heads
        mid = max(hidden // 2, 32)
        self.head_reg = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, mid),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(mid, 1),
        )
        self.head_cls = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, mid),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(mid, 1),
        )
        self.head_aux = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, mid),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(mid, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # x: (B, T, F)
        x = self.input_norm(x)
        x = self.mix(x)  # (B, T, hidden)
        pos = self.pos_emb[:, : x.size(1), :]
        x = x + pos

        # to conv format
        h = x.transpose(1, 2)  # (B, hidden, T)
        h = self.input_proj(h)
        h = self.tcn(h)  # (B, hidden, T)

        # optional SE (channel recalibration)
        if self.se is not None:
            h = self.se(h)

        # prepare for attention pooling
        h_t = h.transpose(1, 2)  # (B, T, hidden)
        B = h_t.size(0)
        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, hidden)
        q = cls  # query is cls token
        k = h_t
        v = h_t
        # attn returns (B, 1, hidden)
        attn_out, _ = self.attn(q, k, v, need_weights=False)
        pooled = attn_out.squeeze(1)  # (B, hidden)

        reg = self.head_reg(pooled).squeeze(-1)
        cls_logits = self.head_cls(pooled).squeeze(-1)
        aux = self.head_aux(pooled).squeeze(-1)
        return reg, cls_logits, aux
