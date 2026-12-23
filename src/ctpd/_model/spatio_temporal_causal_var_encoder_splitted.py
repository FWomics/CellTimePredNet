# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Core components

# Drop entire residual branches at random during training.
class DropPath(nn.Module):
    """Apply stochastic depth to the residual branch."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    # With drop_prob=0.2, each sample has a 20% chance of dropping the branch.
    # The remaining outputs are scaled by 1.25 to preserve the expected value.

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training: # Keep all branches at inference time.
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        # Draw one binary mask value per sample.
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device) # Add uniform noise in [0, 1).
        random_tensor = random_tensor.floor()
        return x / keep_prob * random_tensor # Preserve the expected output.


def _apply_key_mask_(w, key_mask):
    """
    w: [B, E_q, E_k, T] or [B, E_q, E_k]
    key_mask: [B, E] or [B, 1]. True keeps a key and False masks it.
    """
    if key_mask is None:
        return w
    if key_mask.ndim == 2:
        km = key_mask
    elif key_mask.ndim == 1:
        km = key_mask.unsqueeze(0)
    else:
        raise ValueError("key_mask rank must be 2 or 1")

    # mask shape -> [B,1,E] or [B,1,E,1]
    if w.ndim == 4:
        m = (~km.bool()).unsqueeze(1).unsqueeze(-1)  # [B,1,E,1]
    elif w.ndim == 3:
        m = (~km.bool()).unsqueeze(1)                # [B,1,E]
    else:
        raise ValueError("w must be 3D or 4D")

    w.masked_fill_(m, float("-1e9"))
    return w


def _apply_query_mask_(O, query_mask):
    """
    O: [B, E, T] or [B, T, E]
    query_mask: [B, E] or [B, 1]. True keeps a query and False masks it.
    """
    if query_mask is None:
        return O
    if query_mask.ndim == 2:
        qm = query_mask
    elif query_mask.ndim == 1:
        qm = query_mask.unsqueeze(0)
    else:
        raise ValueError("query_mask rank must be 2 or 1")

    if O.ndim != 3:
        raise ValueError("O must be 3D")

    # Handle [B,E,T] layout.
    if O.shape[1] == qm.shape[1]:
        return O * qm.float().unsqueeze(-1)
    # Handle [B,T,E] layout.
    if O.shape[2] == qm.shape[1]:
        return O * qm.float().unsqueeze(1)
    raise ValueError("query_mask incompatible with O shape")


# Multivariate attention with one token per variable

class VarSelfAttentionSingleHead(nn.Module):
    """
    Treat each variable as a token with T temporal features.
    Input and output have shape [B, T, E], where E is the number of variables.

    enable_causal=True:
      w_ij[k] = sum_{t<=k} Q_i(t)*K_j(t) uses a cumulative dot product.
      A has shape [B,E,E,T]. Apply softmax over keys (dim=2) at each step.

    enable_causal=False:
      w_ij = sum_{t} Q_i(t)*K_j(t) uses the full temporal dot product.
      A has shape [B,E,E]. Softmax over keys gives weights shared across time.
    """
    def __init__(self, time_steps: int, enable_causal: bool,
                 dropout: float = 0.0, bias: bool = True):
        super().__init__()
        self.T = time_steps
        self.enable_causal = bool(enable_causal)

        self.scan_layout = "native"

        self.q_proj = nn.Linear(self.T, self.T, bias=bias)
        self.k_proj = nn.Linear(self.T, self.T, bias=bias)
        self.v_proj = nn.Linear(self.T, self.T, bias=bias)
        self.o_proj = nn.Linear(self.T, self.T, bias=bias)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.T ** 0.5

    def forward(self, x, key_mask=None, query_mask=None):
        B, T, E = x.shape
        assert T == self.T, f"time_steps mismatch: got {T}, expected {self.T}"

        # [B,E,T]
        x_t = x.permute(0, 2, 1).contiguous()
        Q = self.q_proj(x_t) # The projection uses a separate input dimension for each time step.
        K = self.k_proj(x_t)
        V = self.v_proj(x_t)

        if self.enable_causal:
            # [B,E,E,T]
            pairwise = (Q.unsqueeze(2) * K.unsqueeze(1)).float()
            if self.scan_layout == "outer":
                w = torch.cumsum(pairwise.movedim(-1, 0).contiguous(), dim=0).movedim(0, -1).contiguous()
            else:
                w = torch.cumsum(pairwise, dim=-1)
            w = w / self.scale
            _apply_key_mask_(w, key_mask)
            A = F.softmax(w, dim=2)
            A = torch.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
            A = self.dropout(A)

            # O: [B,E,T]
            O = (A * V.unsqueeze(1)).sum(dim=2)

        else:
            # Full temporal dot products have shape [B,E,E].
            w = torch.matmul(Q, K.transpose(-1, -2)) / self.scale
            _apply_key_mask_(w, key_mask)
            A = F.softmax(w, dim=2)
            A = torch.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
            A = self.dropout(A)

            # O[b,i,t] = sum_j A[b,i,j] * V[b,j,t]
            O = torch.einsum("bij,bjt->bit", A, V)

        O = self.o_proj(O)
        O = self.dropout(O)

        # Mask the output of selected queries.
        O = _apply_query_mask_(O, query_mask)  # [B,E,T]

        return O.permute(0, 2, 1).contiguous()  # [B,T,E]


class VarSelfAttentionMultiHead(nn.Module):
    """
    Stack independent attention heads as [B,T,E,H] and project across H to [B,T,E].
    """
    def __init__(self, time_steps: int, num_heads: int, enable_causal: bool,
                 dropout: float = 0.0, bias: bool = True):
        super().__init__()
        assert num_heads >= 1
        self.T = time_steps
        self.H = num_heads
        self.heads = nn.ModuleList([
            VarSelfAttentionSingleHead(time_steps, enable_causal=enable_causal,
                                       dropout=dropout, bias=bias)
            for _ in range(num_heads)
        ])
        self.head_mixer = nn.Linear(self.H, 1, bias=True)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x, key_mask=None, query_mask=None):
        outs = [h(x, key_mask=key_mask, query_mask=None) for h in self.heads]  # [B,T,E] * H
        O = torch.stack(outs, dim=-1)        # [B,T,E,H]
        O = self.head_mixer(O).squeeze(-1)   # [B,T,E]
        O = self.out_dropout(O)

        if query_mask is not None:
            Oe = O.permute(0, 2, 1).contiguous()  # [B,E,T]
            Oe = _apply_query_mask_(Oe, query_mask)
            O = Oe.permute(0, 2, 1).contiguous()
        return O


class FeedForwardTime(nn.Module):
    """Transpose [B,T,E] to [B,E,T], map T to hidden and back to T, then transpose back."""
    def __init__(self, time_steps: int, hidden_scale: int = 4,
                 dropout: float = 0.0, bias: bool = True):
        super().__init__()
        self.T = time_steps
        hidden = hidden_scale * time_steps
        self.fc1 = nn.Linear(self.T, hidden, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, self.T, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        xe = x.permute(0, 2, 1).contiguous()     # [B,E,T]
        y = self.fc2(self.dropout(self.act(self.fc1(xe))))
        y = self.dropout(y)                       # [B,E,T]
        return y.permute(0, 2, 1).contiguous()    # [B,T,E]


class VarEncoderLayer(nn.Module):
    """
    Pre-normalized encoder layer with variable tokens and optional causal attention.
    Apply layer normalization over T before attention and before the feed-forward block.
    """
    def __init__(self, time_steps: int, num_heads: int = 4, enable_causal: bool = True,
                 attn_dropout: float = 0.0, ffn_dropout: float = 0.0,
                 drop_path: float = 0.0, ffn_scale: int = 4):
        super().__init__()
        self.T = time_steps
        self.ln1 = nn.LayerNorm(self.T)
        self.attn = VarSelfAttentionMultiHead(time_steps, num_heads,
                                              enable_causal=enable_causal,
                                              dropout=attn_dropout, bias=True)
        self.dp1  = DropPath(drop_path)

        self.ln2 = nn.LayerNorm(self.T)
        self.ffn = FeedForwardTime(time_steps, hidden_scale=ffn_scale,
                                   dropout=ffn_dropout, bias=True)
        self.dp2  = DropPath(drop_path)

    def forward(self, x, key_mask=None, query_mask=None):
        # Apply pre-normalized attention with a residual connection.
        xe = x.permute(0, 2, 1).contiguous()              # [B,E,T]
        y = self.ln1(xe).permute(0, 2, 1).contiguous()    # [B,T,E]
        y = self.attn(y, key_mask=key_mask, query_mask=query_mask)
        x = x + self.dp1(y) # Preserve the input through the residual path.

        # Apply the pre-normalized feed-forward block with a residual connection.
        xe = x.permute(0, 2, 1).contiguous()
        y = self.ln2(xe).permute(0, 2, 1).contiguous()
        y = self.ffn(y)
        x = x + self.dp2(y)
        return x


class VarEncoder(nn.Module):
    """Encode [B,T,C] with one token per variable and T features per token."""
    def __init__(self, time_steps: int, depth: int = 4, num_heads: int = 4,
                 enable_causal: bool = True,
                 attn_dropout: float = 0.0, ffn_dropout: float = 0.0,
                 drop_path: float = 0.0, ffn_scale: int = 4, final_ln: bool = True):
        super().__init__()
        self.layers = nn.ModuleList([
            VarEncoderLayer(time_steps, num_heads, enable_causal=enable_causal,
                            attn_dropout=attn_dropout, ffn_dropout=ffn_dropout,
                            drop_path=drop_path if isinstance(drop_path, float) else drop_path[i],
                            ffn_scale=ffn_scale)
            for i in range(depth)
        ])
        self.final_ln = nn.LayerNorm(time_steps) if final_ln else None

    def forward(self, x, key_mask=None, query_mask=None):
        for layer in self.layers:
            x = layer(x, key_mask=key_mask, query_mask=query_mask)
        if self.final_ln is not None:
            xe = x.permute(0, 2, 1).contiguous()  # [B,C,T]
            xe = self.final_ln(xe)
            x  = xe.permute(0, 2, 1).contiguous() # [B,T,C]
        return x


# Transformer with one token per time step

class TimeEncoderLayer(nn.Module):
    """
    Use time steps as tokens and C channels as the embedding dimension.
    Normalize over C before temporal attention and before the feed-forward block.
    When enable_causal is set, mask future time steps with an upper triangular mask.
    """
    def __init__(self, embed_dim: int, num_heads: int = 4, enable_causal: bool = False,
                 attn_dropout: float = 0.0, ffn_dropout: float = 0.0,
                 drop_path: float = 0.0, ffn_scale: int = 4):
        super().__init__()
        self.C = embed_dim
        self.enable_causal = bool(enable_causal)

        self.ln1 = nn.LayerNorm(self.C)
        self.attn = nn.MultiheadAttention(self.C, num_heads,
                                          dropout=attn_dropout,
                                          batch_first=True)
        self.dp1 = DropPath(drop_path)

        self.ln2 = nn.LayerNorm(self.C)
        hidden = ffn_scale * self.C
        self.ffn = nn.Sequential(
            nn.Linear(self.C, hidden),
            nn.GELU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(hidden, self.C),
            nn.Dropout(ffn_dropout),
        )
        self.dp2 = DropPath(drop_path)

    def _causal_attn_mask(self, T: int, device):
        # True entries above the diagonal block attention to future steps.
        return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, x, key_mask=None, query_mask=None):
        # x: [B,T,C]
        B, T, C = x.shape
        assert C == self.C

        # Normalize over channels before temporal self-attention.
        y = self.ln1(x)
        attn_mask = self._causal_attn_mask(T, x.device) if self.enable_causal else None
        y, _ = self.attn(y, y, y, attn_mask=attn_mask, need_weights=False)
        x = x + self.dp1(y)

        # Normalize over channels before the feed-forward block.
        y = self.ln2(x)
        y = self.ffn(y)
        x = x + self.dp2(y)

        # The key and query masks apply to variables only.
        # This branch does not use a time padding mask.
        return x


class TimeEncoder(nn.Module):
    """Encode time tokens with an optional causal attention mask."""
    def __init__(self, embed_dim: int, time_steps: int, depth: int = 4, num_heads: int = 4,
                 enable_causal: bool = False,
                 attn_dropout: float = 0.0, ffn_dropout: float = 0.0,
                 drop_path: float = 0.0, ffn_scale: int = 4, final_ln: bool = True):
        super().__init__()
        self.layers = nn.ModuleList([
            TimeEncoderLayer(embed_dim, num_heads, enable_causal=enable_causal,
                             attn_dropout=attn_dropout, ffn_dropout=ffn_dropout,
                             drop_path=drop_path if isinstance(drop_path, float) else drop_path[i],
                             ffn_scale=ffn_scale)
            for i in range(depth)
        ])
        self.final_ln = nn.LayerNorm(embed_dim) if final_ln else None
        self.time_steps = time_steps

    def forward(self, x, key_mask=None, query_mask=None):
        # x: [B,T,C]
        B, T, C = x.shape
        assert T == self.time_steps, f"time_steps mismatch: got {T}, expected {self.time_steps}"
        for layer in self.layers:
            x = layer(x)
        if self.final_ln is not None:
            x = self.final_ln(x)
        return x


# Spatial encoder

class SpatioTemporalCausalVarEncoder(nn.Module):
    """
    Encode temporal features independently at each spatial location.
      - With enable_multivar=True, VarEncoder treats variables as tokens.
      - With enable_multivar=False, TimeEncoder treats time steps as tokens.
      - With enable_causal=True, each encoder uses its own causal mechanism.
          VarEncoder accumulates dot products through the current step.
          TimeEncoder masks future time steps.
      - With both options disabled, time tokens attend to the full sequence.
    Input x has shape [B, T, C, H, W].
    Only VarEncoder uses key_mask and query_mask of shape [B, C, H, W].
    Output y has shape [B, T, C, H, W].
    """
    def __init__(self, time_steps: int, depth: int = 4, num_heads: int = 4,
                 attn_dropout: float = 0.0, ffn_dropout: float = 0.0,
                 drop_path: float = 0.0, ffn_scale: int = 4, final_ln: bool = True,
                 enable_multivar: bool = True, enable_causal: bool = True,
                 scan_layout: str = "native"):
        super().__init__()
        if scan_layout not in {"native", "outer"}:
            raise ValueError(f"Unknown scan_layout: {scan_layout}")
        self.enable_multivar = bool(enable_multivar)
        self.enable_causal = bool(enable_causal)
        self.time_steps = time_steps

        # VarEncoder needs only the sequence length at initialization.
        # TimeEncoder also needs the channel count C for its embedding dimension.
        # Initialize it on the first forward pass when C is known.
        self._core = None
        self._core_cfg = dict(
            time_steps=time_steps, depth=depth, num_heads=num_heads,
            attn_dropout=attn_dropout, ffn_dropout=ffn_dropout,
            drop_path=drop_path, ffn_scale=ffn_scale, final_ln=final_ln,
            enable_causal=enable_causal
        )

        if self.enable_multivar:
            self._core = VarEncoder(
                time_steps=time_steps,
                depth=depth,
                num_heads=num_heads,
                enable_causal=enable_causal,
                attn_dropout=attn_dropout,
                ffn_dropout=ffn_dropout,
                drop_path=drop_path,
                ffn_scale=ffn_scale,
                final_ln=final_ln,
            )
            for module in self._core.modules():
                if isinstance(module, VarSelfAttentionSingleHead):
                    module.scan_layout = scan_layout

    @staticmethod
    def _prep_mask(mask, B, C, H, W, device):
        """Reshape supported masks to [B*H*W, C] for multivariate attention."""
        if mask is None:
            return None
        if mask.ndim != 4:
            raise ValueError("mask must be 4D [B,C,H,W] or broadcastable variants")
        mb = mask
        if mb.shape[0] == 1 and B > 1:
            mb = mb.expand(B, *mb.shape[1:])
        if mb.shape[1] == 1 and C > 1:
            mb = mb.expand(mb.shape[0], C, *mb.shape[2:])
        if mb.shape[2] == 1 and H > 1:
            mb = mb.expand(mb.shape[0], mb.shape[1], H, mb.shape[3])
        if mb.shape[3] == 1 and W > 1:
            mb = mb.expand(mb.shape[0], mb.shape[1], mb.shape[2], W)
        assert mb.shape == (B, C, H, W)
        mb = mb.permute(0, 2, 3, 1).contiguous().view(B * H * W, C)
        return mb.to(device)

    def forward(self, x, key_mask=None, query_mask=None):
        """
        x: [B, T, C, H, W]
        """
        B, T, C, H, W = x.shape
        assert T == self.time_steps, f"time_steps mismatch: got {T}, expected {self.time_steps}"
        device = x.device

        # [B,T,C,H,W] -> [B,H,W,T,C] -> [B*H*W,T,C]
        x_flat = x.permute(0, 3, 4, 1, 2).contiguous().view(B * H * W, T, C)

        # Initialize TimeEncoder with embed_dim=C.
        if not self.enable_multivar: # if self.enable_multivar == False:
            if self._core is None:
                cfg = self._core_cfg
                self._core = TimeEncoder(
                    embed_dim=C,
                    time_steps=cfg["time_steps"],
                    depth=cfg["depth"],
                    num_heads=cfg["num_heads"],
                    enable_causal=cfg["enable_causal"],
                    attn_dropout=cfg["attn_dropout"],
                    ffn_dropout=cfg["ffn_dropout"],
                    drop_path=cfg["drop_path"],
                    ffn_scale=cfg["ffn_scale"],
                    final_ln=cfg["final_ln"],
                ).to(device)

            y_flat = self._core(x_flat)  # Time tokens do not use the variable masks.

        else:
            key_m_flat   = self._prep_mask(key_mask,   B, C, H, W, device)
            query_m_flat = self._prep_mask(query_mask, B, C, H, W, device)
            y_flat = self._core(x_flat, key_mask=key_m_flat, query_mask=query_m_flat)

        # Restore spatial dimensions and reorder [B,H,W,T,C] to [B,T,C,H,W].
        y = y_flat.view(B, H, W, T, C).permute(0, 3, 4, 1, 2).contiguous()
        return y
