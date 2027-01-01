import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
        def __init__(self ,  freq_bins ,N_frames , dropout ,kernel_size , Dilations ,
                     in_channels=4 , base_channels=16 , out_channels=1):
            super(Model, self).__init__()
            self.freq_bins = freq_bins
            self.n_frames =N_frames
            self.dropout = nn.Dropout(dropout)
            self.kernel_size = kernel_size
            self.dilations = Dilations
            if kernel_size % 2 == 0:
                raise ValueError("kernel_size must be odd to keep spatial shape")
            # layers
            self.convs = nn.ModuleList([
                nn.Conv2d(
                    in_channels if i == 0 else base_channels,
                    base_channels,
                    kernel_size=self.kernel_size,
                    dilation=d,
                    padding=d * (kernel_size // 2),
                )
                for i, d in enumerate(self.dilations)
            ])
            self.bns = nn.ModuleList([
                nn.BatchNorm2d(base_channels) for _ in self.dilations
            ])
            self.head = nn.Conv2d(base_channels, out_channels, kernel_size=1)

        def forward(self, x):
            if x.dim() == 3:
                x = x.unsqueeze(0)
            h = x
            for conv, bn in zip(self.convs, self.bns):
                h = F.relu(bn(conv(h)))
                h = self.dropout(h)
            return th.sigmoid(self.head(h))


def model_mask(Z: np.ndarray, model: nn.Module, device=None) -> np.ndarray:
    """Turn complex Z (channels, freq_bins, frames) into a real mask (1, F, T)."""
    z = np.asarray(Z)
    if z.ndim != 3:
        raise ValueError("Z must have shape (channels, freq_bins, frames)")
    x = np.concatenate([z.real, z.imag], axis=0)[None, ...].astype(np.float32)
    dev = device or next(model.parameters()).device
    model.eval()
    with th.no_grad():
        m = model(th.from_numpy(x).to(dev))
    return m[0].cpu().numpy().astype(np.float32)
