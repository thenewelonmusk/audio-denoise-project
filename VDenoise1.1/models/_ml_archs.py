"""
models/_ml_archs.py - PyTorch model architectures for exported local models in ``ml/models/``.

Prefixed with ``_`` so EngineRegistry's AST scanner ignores this file at startup.
Imported lazily inside ``initialize()`` only when one of the local ``.pt`` engines
(``dtln_v2``, ``gtcrn48_v2``, ``gtcrn_distilled_v2``) is instantiated.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F


def _erb_groups(n_freq: int, n_bands: int) -> torch.Tensor:
    """Contiguous frequency-band grouping matrix [n_bands, n_freq] (row-normalized)."""
    edges = torch.linspace(0, n_freq, n_bands + 1).round().long()
    mat = torch.zeros(n_bands, n_freq)
    for b in range(n_bands):
        lo, hi = int(edges[b]), int(max(edges[b + 1], edges[b] + 1))
        mat[b, lo:hi] = 1.0 / max(hi - lo, 1)
    return mat


def _istft(
    spec: torch.Tensor,
    length: int,
    window: torch.Tensor,
    n_fft: int = 512,
    hop: int = 256,
) -> torch.Tensor:
    return torch.istft(
        spec,
        n_fft=n_fft,
        hop_length=hop,
        window=window,
        length=length,
        normalized=False,
    )


class _ConvBlock(nn.Module):
    """(2+1)D factorized conv: temporal (3,1) then spectral (1,5), GELU."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.t = nn.Conv2d(cin, cout, (3, 1), padding=(1, 0))
        self.s = nn.Conv2d(cout, cout, (1, 5), padding=(0, 2))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.s(self.act(self.t(x))))


class _UpBlock(nn.Module):
    """Frequency-upsampling decoder block with skip connection."""

    def __init__(self, cin: int, cskip: int, cout: int) -> None:
        super().__init__()
        self.t = nn.ConvTranspose2d(cin, cout, (3, 1), padding=(1, 0))
        self.s = nn.Conv2d(cout + cskip, cout, (1, 5), padding=(0, 2))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.act(self.t(x))
        x = F.interpolate(x, size=(x.shape[2], skip.shape[-1]), mode="nearest")
        x = torch.cat([x, skip], dim=1)
        return self.act(self.s(x))


class GTCRNTiny(nn.Module):
    """GTCRN-inspired: ERB-compressed (2+1)D conv U-Net + GRU bottleneck."""

    def __init__(
        self,
        width: int = 12,
        rnn_hidden: int = 64,
        n_fft: int = 512,
        hop: int = 256,
        n_erb: int = 56,
    ) -> None:
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        n_freq = n_fft // 2 + 1
        self.register_buffer("erb_mat", _erb_groups(n_freq, n_erb), persistent=False)
        chs = [width, width * 2, width * 4, width * 8]
        self.inp = nn.Conv2d(2, chs[0], (1, 5), padding=(0, 2))
        self.enc = nn.ModuleList([_ConvBlock(chs[i], chs[i]) for i in range(4)])
        self.down = nn.ModuleList(
            [nn.Conv2d(chs[i], chs[i + 1], (1, 2), stride=(1, 2)) for i in range(3)]
        )
        self.norm = nn.GroupNorm(1, chs[3])
        self.rnn = nn.GRU(chs[3], rnn_hidden, batch_first=True)
        self.rnn_proj = nn.Linear(rnn_hidden, chs[3])
        self.dec = nn.ModuleList(
            [_UpBlock(chs[i], chs[i - 1], chs[i - 1]) for i in range(3, 0, -1)]
        )
        self.mask = nn.Conv2d(chs[0], 1, (1, 5), padding=(0, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, T = x.shape
        window = self.window.to(device=x.device, dtype=x.dtype)
        erb_mat = self.erb_mat.to(device=x.device, dtype=x.dtype)
        spec = torch.stft(
            x, self.n_fft, self.hop, window=window, return_complex=True
        )  # [B, F, T']
        mag = spec.abs().transpose(1, 2)  # [B, T', F]
        log_mag = torch.log1p(mag)
        erb = torch.einsum("btf,ef->bte", mag, erb_mat)
        erb_bins = torch.einsum("bte,ef->btf", erb, erb_mat)
        feat = torch.stack([log_mag, erb_bins], dim=1)  # [B, 2, T', F]
        h = self.inp(feat)
        skips = []
        for i in range(4):
            h = self.enc[i](h)
            skips.append(h)
            if i < 3:
                h = self.down[i](h)
        y = self.norm(h.mean(dim=-1)).permute(0, 2, 1)
        y, _ = self.rnn(y)
        y = self.rnn_proj(y).permute(0, 2, 1)
        h = h + y.unsqueeze(-1)
        for i, up in enumerate(self.dec):
            h = up(h, skips[2 - i])
        mask = torch.sigmoid(self.mask(h)).squeeze(1)  # [B, T', F]
        enh = spec * mask.transpose(1, 2)
        return _istft(enh, T, window, self.n_fft, self.hop)


class GTCRN48(GTCRNTiny):
    """Fullband 48 kHz variant: n_fft 2048, hop 512, 72 ERB bands, native_sr 48000."""

    def __init__(self, width: int = 12, rnn_hidden: int = 64) -> None:
        super().__init__(
            width=width,
            rnn_hidden=rnn_hidden,
            n_fft=2048,
            hop=512,
            n_erb=72,
        )


class DTLN(nn.Module):
    """DTLN-style two-stage LSTM masking (16 kHz, causal in time, ~0.5M params)."""

    def __init__(self, n_fft: int = 512, hop: int = 128, hidden: int = 196) -> None:
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        n_freq = n_fft // 2 + 1
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.rnn1 = nn.LSTM(n_freq, hidden, batch_first=True)
        self.mask1 = nn.Linear(hidden, n_freq)
        self.rnn2 = nn.LSTM(n_freq * 2, hidden, batch_first=True)
        self.mask2 = nn.Linear(hidden, n_freq)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, T = x.shape
        window = self.window.to(device=x.device, dtype=x.dtype)
        spec = torch.stft(
            x, self.n_fft, self.hop, window=window, return_complex=True
        ).transpose(1, 2)  # [B, T', F]
        mag = spec.abs()
        m1 = torch.sigmoid(self.mask1(torch.relu(self.rnn1(mag)[0])))
        enh1 = spec * m1
        mag1 = enh1.abs()
        m2 = torch.sigmoid(
            self.mask2(torch.relu(self.rnn2(torch.cat([mag, mag1], -1))[0]))
        )
        enh2 = enh1 * m2
        return _istft(enh2.transpose(1, 2), T, window, self.n_fft, self.hop)


ARCH_REGISTRY: Dict[str, Tuple[Type[nn.Module], int]] = {
    "dtln": (DTLN, 16000),
    "gtcrn_tiny": (GTCRNTiny, 16000),
    "gtcrn_48": (GTCRN48, 48000),
}


def build_ml_model(arch: str, **config: Any) -> Tuple[nn.Module, int]:
    """Instantiate an architecture by name and return ``(model, native_sr)``."""
    if arch not in ARCH_REGISTRY:
        raise KeyError(
            f"Unknown arch '{arch}'. Registered: {sorted(ARCH_REGISTRY)}"
        )
    cls, native_sr = ARCH_REGISTRY[arch]
    return cls(**config), native_sr
