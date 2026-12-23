"""Latent-only specialization of model/pipeline_fixed4.py, with identical state keys."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ._model.grid_compressor import GridCompressor
from ._model.masked_convlstm import MaskedConvLSTM
from ._model.spatio_temporal_causal_var_encoder_splitted import SpatioTemporalCausalVarEncoder
from ._model.predict_head import PerCellTimeHead, loss_cell_mse_batched
from ._model.inr_reconstruction_head import ReconstructionHeadINR


class CTPD(nn.Module):
    def __init__(self, latent_dim=64, num_stages=4, device="cpu"):
        super().__init__()
        if latent_dim < 1 or num_stages < 2:
            raise ValueError("latent_dim must be positive and num_stages >= 2")
        self.latent_dim, self.num_stages = int(latent_dim), int(num_stages)
        self.H, self.W = self.latent_dim, 64
        self.grid = GridCompressor(self.H, self.W, device=device)
        self.convlstm = MaskedConvLSTM(in_channels=1, hidden_channels=128, kernel_size=3).to(device)
        self.spatioTemporalCausalVarEncoder = SpatioTemporalCausalVarEncoder(
            time_steps=self.num_stages, depth=2, num_heads=1, attn_dropout=0.1,
            ffn_dropout=0.1, enable_multivar=True, enable_causal=True, scan_layout="outer").to(device)
        self.head = PerCellTimeHead(in_channels=128, Df=128, G_star=1024,
                                    d_cell=self.latent_dim, device=device)
        # Retain the historical unused parameters and their RNG consumption for checkpoint parity.
        self.recon_head = ReconstructionHeadINR(in_channels=128, z_dim=128, pe_freqs=8,
                                               inr_hidden=256, inr_depth=5).to(device)
        self.to(device)

    def predict_per_cell(self, batch_slots, mask, y_pad=None, dnb_feats=None,
                         col_chunk=256, amp_enable=False):
        device = next(self.parameters()).device
        if mask.ndim != 2 or mask.shape[1] != self.num_stages or len(batch_slots) != len(mask):
            raise ValueError("Batch and temporal mask must match the configured number of stages")
        frames, embeddings = [], []
        for slots, valid in zip(batch_slots, mask):
            if len(slots) != self.num_stages:
                raise ValueError("Each sequence must contain num_stages slots, including padding")
            length = sum(s is not None for s in slots)
            if not length or any(s is None for s in slots[:length]) or any(s is not None for s in slots[length:]):
                raise ValueError("Valid slots must form a nonempty left-aligned prefix")
            expected = torch.arange(self.num_stages, device=valid.device) < length
            if not torch.equal(valid.bool(), expected):
                raise ValueError("Mask and valid slots disagree")
            policy = slots[0][2] if len(slots[0]) > 2 else {"bypass_pool": False, "target_width": 64}
            width = int(policy["target_width"]) if policy["bypass_pool"] else self.W
            seq_frames, seq_embeddings = [], []
            for slot in slots:
                if slot is None:
                    frame = torch.zeros(1, self.H, width, device=device)
                    seq_embeddings.append(None)
                else:
                    source, shape = slot[:2]
                    matrix = np.memmap(source, mode="r", dtype="float32", shape=tuple(shape))
                    if shape[0] != self.latent_dim or shape[1] < 1:
                        raise ValueError("Invalid latent sample shape")
                    xt = torch.tensor(matrix, dtype=torch.float32, device="cpu")
                    cols = []
                    for start in range(0, shape[1], 256):
                        block = xt[:, start:start + 256].to(device)
                        cols.append(F.adaptive_avg_pool1d(block.T.unsqueeze(1), self.H).squeeze(1).T)
                    pooled = torch.cat(cols, dim=1)
                    if policy["bypass_pool"]:
                        if pooled.shape[1] > width:
                            raise ValueError("Sample exceeds the recorded cell-axis width")
                        frame = torch.zeros(1, self.H, width, device=device, dtype=pooled.dtype)
                        frame[:, :, :pooled.shape[1]] = pooled.unsqueeze(0)
                    else:
                        frame = F.adaptive_avg_pool1d(pooled.unsqueeze(0), width)
                    seq_embeddings.append(torch.tensor(np.asarray(matrix).T, dtype=torch.float32))
                seq_frames.append(frame.unsqueeze(0))
            frames.append(torch.cat(seq_frames, dim=0).unsqueeze(0))
            embeddings.append(seq_embeddings)
        h = self.convlstm(torch.cat(frames, dim=0), mask)
        encoded = self.spatioTemporalCausalVarEncoder(h, key_mask=None, query_mask=None)
        predictions = self.head(encoded, Xt_source=None, E_source=embeddings,
                                gene_chunk_cols=2048, cell_chunk=4096,
                                normalize=False, amp_enable=amp_enable)
        return predictions, None

    def forward(self, batch_slots, mask, y_pad, dnb_feats=None, **kwargs):
        predictions, _ = self.predict_per_cell(batch_slots, mask, amp_enable=kwargs.get("amp_enable", False))
        loss = loss_cell_mse_batched(predictions, y_pad)
        return loss, loss, 0, 0, 0
