# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import numpy as np
from pathlib import Path

# -----------------------
# 1) 2D Fourier positional encoding
# -----------------------
class Fourier2D(nn.Module):
    def __init__(self, num_freqs: int = 8, include_input: bool = True):
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input
        # Use frequencies 2^k for k = 0, ..., num_freqs - 1.
        freq_bands = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
        self.register_buffer('freq_bands', freq_bands, persistent=False)

    def forward(self, xy: torch.Tensor):
        """
        xy: [N, 2] coordinates (i, j) normalized to [-1, 1]
        return: [N, 2*(include_input?1:0) + 4*num_freqs]
        """
        outs = []
        if self.include_input:
            outs.append(xy)
        # [N, 2] -> [N, 2, 1] -> [N, 2, F]
        angles = xy.unsqueeze(-1) * self.freq_bands
        outs.append(torch.sin(math.pi * angles).reshape(xy.shape[0], -1))
        outs.append(torch.cos(math.pi * angles).reshape(xy.shape[0], -1))
        return torch.cat(outs, dim=-1)

    @property
    def out_dim(self) -> int:
        base = 2 if self.include_input else 0
        return base + 4 * self.num_freqs  # sin/cos for x,y -> 4*num_freqs


# -----------------------
# 2) FiLM modulation
# -----------------------
class FiLMLayer(nn.Module):
    def __init__(self, in_dim, out_dim, cond_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.gamma = nn.Linear(cond_dim, out_dim)
        self.beta = nn.Linear(cond_dim, out_dim)

    def forward(self, x, cond):
        # x has shape [N, Din]. Each row needs a conditioning vector.
        h = self.linear(x)
        # When cond is indexed by batch and time, expand it before this call
        # so that its shape is [N, cond_dim] and its rows align with x.
        return F.relu(h * (1 + self.gamma(cond)) + self.beta(cond))


# -----------------------
# 3) Conditional implicit neural representation (INR)
# Use FiLM to condition each layer on the latent vector z_t for the current time step.
# -----------------------
class ConditionalINR(nn.Module):
    def __init__(self, in_dim: int, cond_dim: int, hidden: int = 256, depth: int = 4):
        super().__init__()
        layers = []
        last = in_dim
        for _ in range(depth - 1):
            layers.append(FiLMLayer(last, hidden, cond_dim))
            last = hidden
        self.layers = nn.ModuleList(layers)
        self.final = nn.Linear(last, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        """
        x:    [N, in_dim] encoded coordinates
        cond: [N, cond_dim] conditioning vectors aligned with the coordinates
        """
        h = x
        for layer in self.layers:
            h = layer(h, cond)
        out = self.final(h)
        return out.squeeze(-1)  # [N]


# -----------------------
# 4) Reconstruction Head
# Pool spatial features and project them to a latent vector z_t per time step.
# Condition the INR on z_t through FiLM.
# Use forward_sampled to predict values at sampled training coordinates.
# Use render to reconstruct the full matrix in blocks.
# -----------------------
class ReconstructionHeadINR(nn.Module):
    def __init__(
        self,
        in_channels: int,          # Input feature channels C
        z_dim: int = 128,          # Latent dimension per time step
        pe_freqs: int = 8,         # Number of Fourier frequency bands
        inr_hidden: int = 256,
        inr_depth: int = 4,
        eps: float = 1e-6
    ):
        super().__init__()
        self.eps = eps
        self.fourier = Fourier2D(num_freqs=pe_freqs, include_input=True)
        pe_out = self.fourier.out_dim

        # Compute a latent vector for each time step.
        # Spatial pooling and projection map [B,T,C,H,W] to [B,T,C] to [B,T,z_dim].
        self.timepool = nn.AdaptiveAvgPool3d((in_channels, 1, 1))  # _extract_z averages spatial dimensions directly.
        self.proj_z = nn.Linear(in_channels, z_dim)

        # Conditional INR
        self.inr = ConditionalINR(in_dim=pe_out, cond_dim=z_dim, hidden=inr_hidden, depth=inr_depth)

        # Optional parameters for reversing output standardization
        # self.out_scale = nn.Parameter(torch.tensor(1.0))
        # self.out_bias  = nn.Parameter(torch.tensor(0.0))

    @torch.no_grad()
    def _norm_coords(self, idx_i: torch.Tensor, idx_j: torch.Tensor, G: int, C: int):
        """
        Map row indices in [0, G-1] and column indices in [0, C-1] to [-1, 1].
        """
        # Avoid division by zero for singleton axes.
        gi = (idx_i.float() / max(G - 1, 1)) * 2 - 1
        gj = (idx_j.float() / max(C - 1, 1)) * 2 - 1
        return torch.stack([gi, gj], dim=-1)

    def _extract_z(self, feat: torch.Tensor) -> torch.Tensor:
        """
        feat: [B,T,C,H,W]
        return: z: [B,T,z_dim]
        """
        B, T, C, H, W = feat.shape
        # Average over H and W while preserving the channel dimension.
        # Project each pooled vector from C features to z_dim.
        pooled = feat.mean(dim=(-1, -2))  # [B,T,C]
        z = self.proj_z(pooled)           # [B,T,z_dim]
        return z

    def forward_sampled(
        self,
        feat: torch.Tensor,                            # [B,T,C,H,W]
        coords_bt: List[List[torch.LongTensor]],       # coords_bt[b][t]: [K,2] (i,j) long tensor on same device
        shapes: List[List[Tuple[int, int]]],           # shapes[b][t] = (G_bt, C_bt)
    ) -> torch.Tensor:
        """
        Predict values at the sampled coordinates during training.
        Concatenate predictions in the same batch and time order as coords_bt.
        The resulting vector has length sum(K_bt) and aligns with the concatenated targets.
        """
        device = feat.device
        B, T, _, _, _ = feat.shape
        z = self._extract_z(feat)  # [B,T,z_dim]

        preds = []
        for b in range(B):
            for t in range(T):
                coords = coords_bt[b][t].to(device)  # [K,2] (i,j)
                K = coords.shape[0]
                if K == 0:
                    continue
                # Normalize the coordinates before applying the Fourier encoding.
                # Use the full matrix dimensions for the current time step.
                # The largest sampled indices may fall short of the matrix boundaries.
                # Gi = int(coords[:, 0].max().item()) + 1
                # Cj = int(coords[:, 1].max().item()) + 1
                Gi, Cj = shapes[b][t]
                xy = self._norm_coords(coords[:, 0], coords[:, 1], Gi, Cj).to(device)  # [K,2]
                xenc = self.fourier(xy)                                                # [K,pe_out]

                # Broadcast z[b, t] to [K, z_dim].
                cond = z[b, t].unsqueeze(0).expand(K, -1)
                y = self.inr(xenc, cond)  # [K]
                preds.append(y)
        if len(preds) == 0:
            return torch.empty(0, device=device)
        return torch.cat(preds, dim=0)

    @torch.no_grad()
    def render(
        self,
        feat: torch.Tensor,                          # [B,T,C,H,W]
        shapes: List[List[Tuple[int, int]]],         # shapes[b][t] = (G_bt, C_bt)
        mask: torch.Tensor,
        g_chunk: int = 2048,
        c_chunk: int = 2048,
        to_memmap_dir: Optional[str] = None,         # Write each matrix to b{b}_t{t}.mmap in this directory.
        dtype=np.float32,
        verbose: bool = True
    ):
        """
        Reconstruct matrices in blocks to limit peak memory use.
        Return nested lists of NumPy arrays when to_memmap_dir is None.
        Otherwise, return the corresponding memory-mapped file paths.
        """
        device = feat.device
        B, T, C, H, W = feat.shape
        z = self._extract_z(feat)  # [B,T,z_dim]

        results = []
        memmap_paths = []
        if to_memmap_dir is not None:
            Path(to_memmap_dir).mkdir(parents=True, exist_ok=True)

        for b in range(B):
            res_b, paths_b = [], []
            for t in range(T):
                if not bool(mask[b, t].item()):
                    res_b.append(None)
                    paths_b.append(None)
                    continue
                G, Cw = shapes[b][t]
                if verbose:
                    print(f"[render] b={b}, t={t}, target=({G},{Cw})")
                # Allocate storage for the reconstructed matrix.
                if to_memmap_dir is None:
                    out = np.zeros((G, Cw), dtype=dtype)
                else:
                    fn = Path(to_memmap_dir) / f"b{b}_t{t}.mmap"
                    # Create or overwrite the memory-mapped file.
                    out_mm = np.memmap(fn, mode="w+", dtype=dtype, shape=(G, Cw))
                    out = out_mm  # Write directly to the memory map.
                    paths_b.append(str(fn))

                # Process one block at a time.
                gi = 0
                while gi < G:
                    g_end = min(gi + g_chunk, G)
                    # Row indices for this block
                    ii = torch.arange(gi, g_end, device=device)
                    cj = 0
                    while cj < Cw:
                        c_end = min(cj + c_chunk, Cw)
                        jj = torch.arange(cj, c_end, device=device)

                        # Build a coordinate grid of shape [Kg*Kc, 2].
                        I, J = torch.meshgrid(ii, jj, indexing='ij')
                        coords = torch.stack([I.reshape(-1), J.reshape(-1)], dim=-1)  # [K,2]
                        # Normalize and encode the coordinates.
                        xy = self._norm_coords(coords[:, 0], coords[:, 1], G, Cw).to(device)
                        xenc = self.fourier(xy)  # [K,pe_out]
                        cond = z[b, t].unsqueeze(0).expand(xenc.size(0), -1)  # [K,z_dim]

                        # Predict the values and write them to the output block.
                        y = self.inr(xenc, cond)  # [K]
                        block = y.detach().cpu().numpy().reshape((g_end - gi, c_end - cj))
                        out[gi:g_end, cj:c_end] = block

                        cj = c_end
                    gi = g_end

                res_b.append(out)
            results.append(res_b)
            memmap_paths.append(paths_b)

        return memmap_paths if to_memmap_dir is not None else results
