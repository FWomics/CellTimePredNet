# masked_convlstm.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3, bias=True):
        super().__init__()
        pad = kernel_size // 2
        self.hidden_channels = hidden_channels
        self.conv = nn.Conv2d(in_channels + hidden_channels, 4*hidden_channels,
                              kernel_size, padding=pad, bias=bias)
        # Conv2d takes [B, C, H, W] and infers the batch size from the input.

    def forward(self, x_t, h_prev, c_prev):
        if h_prev is None:
            B, _, H, W = x_t.shape
            h_prev = x_t.new_zeros(B, self.hidden_channels, H, W)
            c_prev = x_t.new_zeros(B, self.hidden_channels, H, W)
        gates = self.conv(torch.cat([x_t, h_prev], dim=1))
        i,f,o,g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i); f = torch.sigmoid(f); o = torch.sigmoid(o); g = torch.tanh(g)
        c_t = f * c_prev + i * g
        h_t = o * torch.tanh(c_t)  
        return h_t, c_t

# class MaskedConvLSTM(nn.Module):
#     """
#     x:    [B, 4, C_in, H, W] (four time steps)
#     mask: [B, 4] (bool)
#     """
#     def __init__(self, in_channels=1, hidden_channels=128, kernel_size=3):
#         super().__init__()
#         self.cell = ConvLSTMCell(in_channels, hidden_channels, kernel_size)

#     def forward(self, x, mask):
#         assert x.dim()==5 and mask.shape[:1]==x.shape[:1] and x.shape[1]==4
#         B, T, C, H, W = x.shape
#         h_prev = c_prev = None
#         outs = []
#         for t in range(T):
#             x_t = x[:, t]
#             m_t = mask[:, t].view(B,1,1,1).to(x.dtype)
#             h_raw, c_raw = self.cell(x_t, h_prev, c_prev)
#             if h_prev is None:
#                 h_prev, c_prev = h_raw, c_raw
#             else:
#                 h_prev = m_t * h_raw + (1-m_t) * h_prev
#                 c_prev = m_t * c_raw + (1-m_t) * c_prev
#             outs.append(h_prev.unsqueeze(1))
#         return torch.cat(outs, dim=1)  # [B,4,C_h,H,W]

class MaskedConvLSTM(nn.Module):
    """
    x:    [B, T, C_in, H, W] with T time steps
    mask: [B, T] booleans indicating which time steps contain data
    """
    def __init__(self, in_channels=1, hidden_channels=128, kernel_size=3):
        super().__init__()
        self.cell = ConvLSTMCell(in_channels, hidden_channels, kernel_size)

    def forward(self, x, mask):
        assert x.dim() == 5 and mask.shape[0] == x.shape[0]
        B, T, C, H, W = x.shape
        h_prev = c_prev = None
        outs = []

        for t in range(T):
            x_t = x[:, t]
            m_t = mask[:, t].view(B, 1, 1, 1).to(x.dtype)  # Broadcast over channels and spatial dimensions.

            # Compute the candidate LSTM state.
            h_raw, c_raw = self.cell(x_t, h_prev, c_prev)

            if h_prev is None:
                h_prev, c_prev = h_raw, c_raw
            else:
                # Keep the previous state at missing time steps.
                h_prev = m_t * h_raw + (1 - m_t) * h_prev
                c_prev = m_t * c_raw + (1 - m_t) * c_prev

            # Mask the output without resetting the recurrent state.
            h_out = m_t * h_prev
            outs.append(h_out.unsqueeze(1))

        return torch.cat(outs, dim=1)  # [B, T, C_h, H, W]
