# grid_compressor.py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class GridCompressor(nn.Module):
    """
    Map Xt [G, C] to a frame [1, H, W] on the target device.
    Transfer columns in chunks, pool genes to H rows, then pool cells to W columns.
    """
    def __init__(self, H=64, W=64, device='cuda'):
        super().__init__()
        self.H, self.W = H, W
        self.device = torch.device(device)

    @torch.no_grad()
    def forward_one(self, Xt_np: np.ndarray, col_chunk: int = 1024, normalize: bool = False) -> torch.Tensor:
        # Copy read-only memory maps into writable CPU tensors.
        Xt = torch.tensor(Xt_np, dtype=torch.float32, device='cpu')

        if normalize:
            Xt = torch.log1p(Xt.clamp_min(0))
            mean = Xt.mean(dim=1, keepdim=True)                  # Standardize each gene across cells.
            std  = Xt.std(dim=1, keepdim=True).clamp_min(1e-6)
            Xt   = (Xt - mean) / std

        G, C = Xt.shape
        cols = []
        for c0 in range(0, C, col_chunk):
            c1 = min(c0 + col_chunk, C)
            blk = Xt[:, c0:c1].to(self.device, non_blocking=True)     # [G,K]
            x = blk.transpose(0,1).unsqueeze(1)                       # [K,1,G]
            x = F.adaptive_avg_pool1d(x, self.H).squeeze(1).transpose(0,1)  # [H,K]
            cols.append(x)
        HxC = torch.cat(cols, dim=1)                                   # [H,C] (GPU)
        frame = F.adaptive_avg_pool1d(HxC.unsqueeze(0), self.W)        # [1,H,W] (GPU)
        return frame
