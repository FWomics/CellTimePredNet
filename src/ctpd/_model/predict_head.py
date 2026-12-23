# -*- coding: utf-8 -*-
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import amp


# ===============================
# 0) Model device
# ===============================
def get_run_device(module: nn.Module) -> torch.device:
    return next(module.parameters()).device


# ===============================
# 1) Spatial feature projection from [B,T,C,H,W] to [B,T,Df]
# ===============================
class SpatialFeatureProjector(nn.Module):
    """
    Compress spatial features from [B,T,C,H,W] to [B,T,Df].
    First average over H and W.
    Then project each pooled vector to Df features.
    """
    def __init__(self, in_channels, Df):
        super().__init__()
        self.proj = nn.Linear(in_channels, Df)

    def forward(self, x):
        # x: [B,T,C,H,W]
        B, T, C, H, W = x.shape
        x = x.mean(dim=[3, 4])  # [B,T,C]
        x = self.proj(x)        # [B,T,Df]
        return x


# ===============================
# 2) Lightweight cell encoder
# Map Xt [G_t,C_t] to E_t [C_t,d_cell] using adaptive 1D pooling in column chunks.
# Cache embeddings in memory to avoid repeated computation.
# ===============================
class LightCellEncoder(nn.Module):
    """
    Encode each column of Xt [G_t, C_t] as a cell embedding in E_t [C_t, d_cell].
    Pool each gene vector to G_star values and project it to d_cell features.
    Accept a NumPy array, a memory map, or a CPU tensor.
    Transfer columns to the device in chunks to limit memory use.
    With use_mem_cache=True, reuse embeddings indexed by cache_key.
    """
    def __init__(self, G_star=1024, d_cell=64, device='cuda', use_mem_cache=True):
        super().__init__()
        self.G_star = G_star
        self.d_cell = d_cell
        self.device = torch.device(device)
        self.use_mem_cache = use_mem_cache
        self._cache = {}  # key -> Tensor([C_t, d_cell], device=self.device)

        self.proj = nn.Linear(G_star, d_cell, bias=False).to(self.device)

    @staticmethod
    def _cpu_tensor_writable(x):
        if isinstance(x, np.ndarray):
            return torch.tensor(x, dtype=torch.float32, device='cpu')
        elif torch.is_tensor(x):
            return x.detach().to('cpu', dtype=torch.float32)
        else:
            raise TypeError(f"Unsupported input type: {type(x)}")

    @torch.no_grad()
    def _pool_cols_to_Gstar(self, X_blk_cpu):
        """
        Pool a CPU block of shape [G_t, K] to [G_star, K] on the target device.
        """
        x = X_blk_cpu.transpose(0, 1).unsqueeze(1).to(self.device, non_blocking=True)  # [K,1,G_t]
        x = F.adaptive_avg_pool1d(x, self.G_star)                                      # [K,1,G*]
        x = x.squeeze(1).transpose(0, 1).contiguous()                                   # [G*, K]
        return x

    def forward(self, Xt_in, chunk_cols=2048, normalize=True, cache_key=None):
        """
        Xt_in: [G_t, C_t] (np/np.memmap/torch on CPU)
        return: E_t [C_t, d_cell] (on self.device)
        """
        if cache_key and self.use_mem_cache and cache_key in self._cache:
            return self._cache[cache_key]

        Xt = self._cpu_tensor_writable(Xt_in)  # CPU tensor [G_t, C_t]

        # Standardize each gene across cells.
        if normalize:
            Xt = torch.log1p(Xt.clamp_min(0))
            mean = Xt.mean(dim=1, keepdim=True)
            std = Xt.std(dim=1, keepdim=True).clamp_min(1e-6)
            Xt = (Xt - mean) / std

        G_t, C_t = Xt.shape
        outs = []
        for c0 in range(0, C_t, chunk_cols):
            c1 = min(c0 + chunk_cols, C_t)
            X_blk = Xt[:, c0:c1]                      # [G_t, K]  CPU
            Xp = self._pool_cols_to_Gstar(X_blk)      # [G*, K]   device
            E_blk = self.proj(Xp.transpose(0, 1))     # [K, d_cell] device
            outs.append(E_blk.to(self.device))

        E_t = torch.cat(outs, dim=0).to(self.device)  # [C_t, d_cell] device

        if cache_key and self.use_mem_cache:
            self._cache[cache_key] = E_t
        return E_t


# ===============================
# 3) FiLM-conditioned regression head
#    F_seq[B,T,Df] + E_t[C_t,d_cell] -> y_hat[B,C_t]
# ===============================
class CellRegressorFiLM(nn.Module):
    def __init__(self, d_cell=64, Df=128, hidden=128, mlp_hidden=128, dropout=0.0):
        super().__init__()
        self.gamma = nn.Sequential(
            nn.Linear(Df, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, d_cell)
        )
        self.beta = nn.Sequential(
            nn.Linear(Df, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, d_cell)
        )
        self.mlp = nn.Sequential(
            nn.Linear(d_cell, mlp_hidden), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1)
        )

    def forward_one_t(self, f_t, E_t, cell_chunk=4096):
        """
        f_t: [B, Df] conditioning features
        E_t: [C_t, d_cell] cell embeddings
        return: y_hat_t: [B, C_t]
        """
        dev = f_t.device
        E_t = E_t.to(dev)  # Move embeddings to the model device.

        B, Df = f_t.shape
        C_t, d_cell = E_t.shape

        gamma = self.gamma(f_t)[:, None, :]  # [B,1,d_cell]
        beta = self.beta(f_t)[:, None, :]    # [B,1,d_cell]

        outs = []
        for c0 in range(0, C_t, cell_chunk):
            c1 = min(c0 + cell_chunk, C_t)
            e = E_t[c0:c1]                               # [K, d_cell]
            h = gamma * e[None, :, :] + beta            # [B,K,d_cell]
            y = torch.sigmoid(self.mlp(h))              # [B,K,1]
            # y = self.mlp(h)       
            outs.append(y.squeeze(-1))                  # [B,K]
        y_hat = torch.cat(outs, dim=1)                  # [B, C_t]
        return y_hat

    def forward(self, F_seq, E_list, cell_chunk=4096):
        """
        F_seq:  [B, T, Df]
        E_list: list len T, each E_t:[C_t, d_cell]
        return: list len T, each y_hat_t:[B, C_t]
        """
        B, T, Df = F_seq.shape
        assert len(E_list) == T
        outs = []
        for t in range(T):
            E_t = E_list[t]
            if E_t is None:
                outs.append(None)  # Missing time step
            else:
                outs.append(self.forward_one_t(F_seq[:, t, :], E_t, cell_chunk=cell_chunk))
        return outs


# ===============================
# 4) Prediction head with automatic input selection
# ===============================
class PerCellTimeHead(nn.Module):
    """
    The head accepts three input combinations.
      1) Spatial features [B,T,C,H,W] projected to [B,T,Df] and cell inputs.
      2) Features [B,T,Df] and raw matrices in Xt_source.
      3) Features [B,T,Df] and precomputed embeddings in E_source.
    Return one list of T predictions per sequence.
      Each prediction is a [1, C_t] tensor or None for a missing step.
        The leading singleton dimension is retained for loss computation.
    """
    def __init__(self, Df=128, G_star=1024, d_cell=64, device='cuda',
                 in_channels=None, use_mem_cache=True):
        super().__init__()
        self.encoder = LightCellEncoder(G_star=G_star, d_cell=d_cell,
                                        device=device, use_mem_cache=use_mem_cache)
        self.reg = CellRegressorFiLM(d_cell=d_cell, Df=Df,
                                     hidden=128, mlp_hidden=128, dropout=0.1)
        self.has_spatial = in_channels is not None
        if self.has_spatial:
            self.spatial_proj = SpatialFeatureProjector(in_channels, Df)

    @staticmethod
    def _normalize_nested(x, B, name):
        """
        Accepted inputs for x
          - None
          - list(T)
          - list(B)[list(T)]
        Return a list of B sequences of length T, or None.
        """
        if x is None:
            return None
        if isinstance(x, list):
            if len(x) == 0:
                return [[] for _ in range(B)]
            if not isinstance(x[0], list):
                # Wrap a single sequence in a batch dimension.
                return [x]
            if len(x) == B:
                return x
        raise ValueError(f"{name} must be a list of T items, a batch of B such lists, or None.")

    def _forward_one_sequence(self, F_seq_1: torch.Tensor, T: int,
                              Xt_list_1=None, E_list_1=None,
                              gene_chunk_cols=2048, cell_chunk=4096,
                              normalize=True, amp_enable=True, slot_meta_1=None):
        """
        Process one sequence.
        F_seq_1: [1,T,Df]
        Xt_list_1 contains T raw matrices or None.
        E_list_1 contains T cell embeddings or None.
        Return a list of T entries, each a [1, C_t] tensor or None.
        """
        run_device = F_seq_1.device
        # Use precomputed embeddings when available.
        if E_list_1 is not None:
            E_list = E_list_1
        else:
            if Xt_list_1 is None:
                raise ValueError("Provide E_source or Xt_source to obtain cell embeddings.")
            E_list = []
            for t in range(T):
                Xt_t = Xt_list_1[t]
                if Xt_t is None:
                    E_list.append(None)
                    continue
                key = None
                if slot_meta_1 is not None and isinstance(slot_meta_1, list) and t < len(slot_meta_1):
                    key = slot_meta_1[t].get("cache_key", None)
                E_t = self.encoder(Xt_t, chunk_cols=gene_chunk_cols, normalize=normalize, cache_key=key)
                E_list.append(E_t)

        # Apply FiLM-conditioned regression.
        if amp_enable and run_device.type == 'cuda':
            ctx = amp.autocast('cuda', dtype=torch.bfloat16)
        else:
            # Run without automatic mixed precision.
            class _NoOp:
                def __enter__(self): return None
                def __exit__(self, *args): return False
            ctx = _NoOp()

        y_list_1 = []
        with ctx:
            for t in range(T):
                E_t = E_list[t]
                if E_t is None:
                    y_list_1.append(None)
                else:
                    y_t = self.reg.forward_one_t(F_seq_1[:, t, :], E_t, cell_chunk=cell_chunk)  # [1, C_t]
                    y_list_1.append(y_t)
        return y_list_1

    def forward(self, F_seq_or_spatial,
                Xt_source=None, E_source=None, slot_meta=None,
                gene_chunk_cols=2048, cell_chunk=4096,
                normalize=True, amp_enable=True):
        """
        F_seq_or_spatial:
          - [B,T,Df] or
          - [B,T,C,H,W], projected internally to [B,T,Df]
        Xt_source / E_source:
          - A list of T entries, a batch of B such lists, or None
        slot_meta:
          - Optional per-step dictionaries with a "cache_key" for LightCellEncoder
        """
        run_device = get_run_device(self)

        # 1) Prepare the sequence features.
        if F_seq_or_spatial.dim() == 5:   # [B,T,C,H,W]
            if not self.has_spatial:
                raise ValueError("Set in_channels at initialization to process [B,T,C,H,W] inputs.")
            F_seq = self.spatial_proj(F_seq_or_spatial.to(run_device))  # [B,T,Df]
        elif F_seq_or_spatial.dim() == 3:  # [B,T,Df]
            F_seq = F_seq_or_spatial.to(run_device)
        else:
            raise ValueError("F_seq_or_spatial must have shape [B,T,Df] or [B,T,C,H,W].")

        B, T, Df = F_seq.shape

        # 2) Normalize the nesting of inputs, embeddings, and metadata.
        Xt_lists = self._normalize_nested(Xt_source, B, "Xt_source")
        E_lists = self._normalize_nested(E_source, B, "E_source")
        meta_lists = self._normalize_nested(slot_meta, B, "slot_meta")

        # 3) Process each sequence independently.
        results = []
        for b in range(B):
            F_b = F_seq[b:b+1]  # [1,T,Df]
            Xt_b = Xt_lists[b] if Xt_lists is not None else None
            E_b  = E_lists[b]  if E_lists  is not None else None
            M_b  = meta_lists[b] if meta_lists is not None else None

            y_list_b = self._forward_one_sequence(
                F_b, T, Xt_list_1=Xt_b, E_list_1=E_b,
                gene_chunk_cols=gene_chunk_cols, cell_chunk=cell_chunk,
                normalize=normalize, amp_enable=amp_enable, slot_meta_1=M_b
            )
            results.append(y_list_b)
        return results  # One list per sequence, with a [1, C_t] tensor or None per step.


# ===============================
# 5) Batched loss over observed time steps
# ===============================
def loss_cell_mse_batched(y_hat_nested, y_scalar, step_weights=None):
    """
    y_hat_nested[b][t] holds predictions of shape [1, C_t] for sequence b at step t, or None.
    y_scalar contains targets of shape [B, T] or [T].
    Return the scalar loss.
    """
    valid_terms = []
    devices = []

    # Reshape the targets to [B,T,1].
    if torch.is_tensor(y_scalar):
        pass
    else:
        # Find the device of a valid prediction.
        any_dev = None
        for b in range(len(y_hat_nested)):
            for y in y_hat_nested[b]:
                if (y is not None) and torch.is_tensor(y):
                    any_dev = y.device
                    break
            if any_dev is not None:
                break
        if any_dev is None:
            any_dev = torch.device('cpu')
        y_scalar = torch.tensor(y_scalar, dtype=torch.float32, device=any_dev)

    if y_scalar.dim() == 1:
        y_scalar = y_scalar[None, :, None]  # [1,T,1]
    elif y_scalar.dim() == 2:
        y_scalar = y_scalar[:, :, None]     # [B,T,1]
    else:
        raise ValueError("y_scalar must have shape [T] or [B,T].")

    B = len(y_hat_nested)
    T = len(y_hat_nested[0]) if B > 0 else 0
    if step_weights is not None:
        if step_weights.shape != (B, T):
            raise ValueError("step_weights must match the [B,T] dimensions of the predictions.")
        if not torch.isfinite(step_weights).all().item() or (step_weights < 0).any().item():
            raise ValueError("step_weights must be finite and nonnegative.")

    # Accumulate mean squared errors over valid steps.
    loss = 0.0
    count = 0
    for b in range(B):
        seq_len_cnt = 0 # Number of valid steps in this sequence
        seq_loss = 0 # Sum of per-step losses for this sequence
        for t in range(T):
            y = y_hat_nested[b][t]
            if y is None:
                continue
            seq_len_cnt += 1
            # Use the same scalar target for all C_t cells at this time step.
            dev = y.device
            target_bt = (y_scalar[b:b+1, t:t+1, :]).to(dev)  # Select the target for sequence b at step t.
            diff = y - target_bt  # Broadcast the target across cells.
            term = (diff ** 2).mean() # Average over cells within this step.
            if step_weights is not None:
                term = term * step_weights[b, t].to(dev)
            seq_loss = seq_loss + term
            # loss = loss + (diff ** 2).mean()
            count += 1
        # Average over the valid steps of this sequence.
        # Importance weights retain the original length denominator, not weights.sum().
        loss = loss + seq_loss/seq_len_cnt # Add the sequence mean to the batch total.

    if count == 0:
        raise ValueError("loss_cell_mse_batched requires at least one valid time step.")
    # return loss / count
    return loss / B  # Weight each sequence equally.

def reg_monotonic_and_equidistant_batched(y_hat_nested):
    """
    Compute temporal penalties from the mean prediction across cells at each valid step.
      - Monotonicity penalizes decreases using mean(ReLU(mean_t - mean_{t+1})).
      - Equal spacing penalizes squared deviations of successive increments from 1/T_b.
    Skip missing steps. T_b is the number of valid steps in the sequence.
    """
    B = len(y_hat_nested)
    mono_acc = 0.0
    eq_acc = 0.0
    b_count = 0

    for b in range(B):
        # Collect the mean prediction for each valid step.
        mean_list = []
        for y in y_hat_nested[b]:
            if y is None:
                continue
            mean_list.append(y.mean(dim=1))  # [1]
        if len(mean_list) < 2:
            continue
        means = torch.stack(mean_list, dim=1)  # [1, Tb]
        Tb = means.shape[1]

        mono = F.relu(means[:, :-1] - means[:, 1:]).mean()
        step = 1.0 / Tb
        eq = ((means[:, 1:] - means[:, :-1]) - step).pow(2).mean()

        mono_acc = mono_acc + mono
        eq_acc = eq_acc + eq
        b_count += 1

    if b_count == 0:
        # Return zeros when no sequence has enough valid steps.
        zero = torch.tensor(0.0)
        return zero, zero

    mono_avg = mono_acc / b_count
    eq_avg = eq_acc / b_count
    return mono_avg, eq_avg
