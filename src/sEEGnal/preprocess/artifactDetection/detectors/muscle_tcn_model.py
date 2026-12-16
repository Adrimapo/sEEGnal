# -*- coding: utf-8 -*-
"""

Input and network of the muscle TCN, inference only, as the fold weights were trained with.

Output frame j covers view samples [10 j, 10 j + 10), i.e. recording seconds from (first_samp + 10 j) / sfreq.

"""

import numpy as np
import scipy.fft
import scipy.signal
import torch
import torch.nn.functional as F
from torch import nn

FRAME = 10  # samples per output frame (20 ms at 500 Hz)
HIGHPASS_HZ = 20.0
HIGHPASS_ORDER = 4
MAD_TO_SD = 1.4826
LOG_EPS = 1e-4


# ---------------------------------------------------------------- input


def to_config_order(data, ch_names, channels):
    """(len(channels), n) array in `channels` order, absent channels as zeros; and the presence mask."""
    index = {name: i for i, name in enumerate(list(ch_names))}
    out = np.zeros((len(channels), data.shape[1]), dtype=data.dtype)
    present = np.array([name in index for name in channels])
    for row, name in enumerate(channels):
        if name in index:
            out[row] = data[index[name]]
    return out, present


def highpass(data, sfreq, cutoff=HIGHPASS_HZ, order=HIGHPASS_ORDER):
    """Zero-phase Butterworth high-pass along the last axis."""
    sos = scipy.signal.butter(order, cutoff, btype="highpass", fs=sfreq, output="sos")
    return scipy.signal.sosfiltfilt(sos, data, axis=-1)


def highpass_min_samples(order=HIGHPASS_ORDER):
    """Fewest samples the zero-phase high-pass accepts (sosfiltfilt needs more than its edge padding)."""
    sections = (order + 1) // 2
    return 3 * (2 * sections + 1) + 1


def robust_normalise(data):
    """Each row centred by its median and divided by 1.4826 x MAD; rows without scale become zeros."""
    data = np.asarray(data, dtype=np.float64)
    centre = np.median(data, axis=1, keepdims=True)
    scale = MAD_TO_SD * np.median(np.abs(data - centre), axis=1, keepdims=True)
    ok = scale[:, 0] > 1e-12
    out = np.zeros_like(data)
    out[ok] = (data[ok] - centre[ok]) / scale[ok]
    return out


def model_input(view, channels, cutoff=HIGHPASS_HZ, order=HIGHPASS_ORDER):
    """(len(channels), n_samples) float32 network input: high-passed, robustly scaled, absent channels as zeros."""

    data, present = to_config_order(np.asarray(view["data"], dtype=np.float64), view["ch_names"], channels)
    filtered = np.zeros_like(data)
    if present.any():
        filtered[present] = highpass(data[present], view["sfreq"], cutoff, order)
    return robust_normalise(filtered).astype(np.float32)


# ---------------------------------------------------------------- network


def frame_power(x, frame=FRAME, eps=LOG_EPS):
    """log(mean of x^2 over non-overlapping frames): output frame j from samples [frame j, frame j + frame)."""
    return torch.log(F.avg_pool1d(x * x, kernel_size=frame, stride=frame) + eps)


class DepthwiseConv(nn.Module):
    """Depthwise "same" Conv1d without bias, computed by FFT (the form the weights were trained with)."""

    def __init__(self, channels, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)  # nn.Conv1d's default

    def forward(self, x):
        n_samples, kernel = x.shape[-1], self.weight.shape[-1]
        n = scipy.fft.next_fast_len(n_samples + kernel - 1, real=True)
        spectrum = torch.fft.rfft(x, n=n) * torch.fft.rfft(torch.flip(self.weight[:, 0], [-1]), n=n)
        return torch.fft.irfft(spectrum, n=n)[..., kernel // 2:kernel // 2 + n_samples]


class ResidualBlock(nn.Module):

    def __init__(self, channels, kernel_size, dilation, dropout):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=padding)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=padding)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.dropout(F.relu(self.bn1(self.conv1(x))))
        return x + self.bn2(self.conv2(y))


class MuscleTCN(nn.Module):
    """(batch, channels, samples) -> (batch, samples // frame) logits; shipped values in params.json "model"."""

    def __init__(self, n_channels=58, n_filters=24, temporal_kernel=25, frame=FRAME, block_kernel=5,
                 dilations=(1, 2, 4, 8), dropout=0.1, relative=False, baseline_quantile=0.5):
        super().__init__()
        self.frame = frame
        self.relative = relative
        self.baseline_quantile = baseline_quantile
        self.spatial = nn.Conv1d(n_channels, n_filters, 1, bias=False)
        self.temporal = DepthwiseConv(n_filters, temporal_kernel)
        if relative:
            self.mix = nn.Parameter(torch.ones(n_filters))
        self.norm = nn.BatchNorm1d(n_filters)
        self.blocks = nn.Sequential(*[ResidualBlock(n_filters, block_kernel, d, dropout) for d in dilations])
        self.head = nn.Conv1d(n_filters, 1, 1)

    def band_power(self, x):
        """(batch, channels, samples) -> (batch, filters, samples // frame) log band power."""
        return frame_power(self.temporal(self.spatial(x)), self.frame)

    def baseline(self, power):
        """(batch, filters, 1): the `baseline_quantile` quantile over time of a log band power."""
        power = power.detach()
        if self.baseline_quantile == 0.5:
            return power.median(dim=-1, keepdim=True).values
        return torch.quantile(power, self.baseline_quantile, dim=-1, keepdim=True)

    def forward(self, x):
        power = self.band_power(x)
        if self.relative:
            power = power - self.mix[None, :, None] * self.baseline(power)
        return self.head(self.blocks(self.norm(power)))[:, 0]


def predict(model, x):
    """Frame probabilities (float32, samples // frame) of a whole recording; x is model_input's output."""

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None])
    return torch.sigmoid(logits)[0].numpy()
