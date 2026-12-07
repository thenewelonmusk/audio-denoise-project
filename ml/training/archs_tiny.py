"""Ultra-light speech-enhancement architectures for the "small but capable" track.

Registered into the same registry as training/archs.py (imported there). Both
models are 16 kHz-native (paper design point; the adapters/training loop
resample), both use STFT-domain masking with noisy-phase reuse - the lesson
from the Mamba experiment: never regenerate waveform phase directly.

- gtcrn_tiny: GTCRN-inspired (arXiv 2305.15838) - (2+1)D factorized conv U-Net
  over ERB-compressed log-magnitude, GRU bottleneck, sigmoid magnitude mask.
- dtln: DTLN-style (Felsberger et al.) two-stage LSTM masking, causal in time.

Both targets: < 1M params, CPU-realtime; distillation students for DFN3.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _erb_groups(n_freq: int, n_bands: int):
    """Contiguous frequency-band grouping matrix [n_bands, n_freq] (row-normalized)."""
    edges = torch.linspace(0, n_freq, n_bands + 1).round().long()
    mat = torch.zeros(n_bands, n_freq)
    for b in range(n_bands):
        lo, hi = int(edges[b]), int(max(edges[b + 1], edges[b] + 1))
        mat[b, lo:hi] = 1.0 / max(hi - lo, 1)
    return mat


def _stft_params():
    return dict(n_fft=512, hop=256, win=torch.hann_window(512))


def _istft(spec, length, window, n_fft=512, hop=256):
    return torch.istft(spec, n_fft=n_fft, hop_length=hop, window=window,
                       length=length, normalized=False)


class _ConvBlock(nn.Module):
    """(2+1)D factorized conv: temporal (3,1) then spectral (1,5), GELU."""
    def __init__(self, cin, cout):
        super().__init__()
        self.t = nn.Conv2d(cin, cout, (3, 1), padding=(1, 0))
        self.s = nn.Conv2d(cout, cout, (1, 5), padding=(0, 2))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.s(self.act(self.t(x))))


class _UpBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.t = nn.ConvTranspose2d(cin, cout, (3, 1), padding=(1, 0))
        self.s = nn.Conv2d(cout + cskip, cout, (1, 5), padding=(0, 2))
        self.act = nn.GELU()

    def forward(self, x, skip):
        x = self.act(self.t(x))
        # upsample freq only (last dim); time resolution is already correct
        x = F.interpolate(x, size=(x.shape[2], skip.shape[-1]), mode="nearest")
        x = torch.cat([x, skip], dim=1)
        return self.act(self.s(x))


class GTCRNTiny(nn.Module):
    """GTCRN-inspired: ERB-compressed (2+1)D conv U-Net + GRU bottleneck
    (frequency mean-pooled) + sigmoid magnitude mask with noisy phase reuse.
    16 kHz native. RNN context is flat (norm/rnn/rnn_proj at top level) to
    match the Kaggle-trained checkpoints."""

    def __init__(self, width: int = 12, rnn_hidden: int = 64, n_fft: int = 512,
                 hop: int = 256, n_erb: int = 56):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        n_freq = n_fft // 2 + 1
        self.register_buffer("erb_mat", _erb_groups(n_freq, n_erb), persistent=False)
        chs = [width, width * 2, width * 4, width * 8]
        self.inp = nn.Conv2d(2, chs[0], (1, 5), padding=(0, 2))   # [log_mag, erb_feat] stacked
        self.enc = nn.ModuleList([_ConvBlock(chs[i], chs[i]) for i in range(4)])
        self.down = nn.ModuleList([nn.Conv2d(chs[i], chs[i + 1], (1, 2), stride=(1, 2))
                                   for i in range(3)])
        self.norm = nn.GroupNorm(1, chs[3])
        self.rnn = nn.GRU(chs[3], rnn_hidden, batch_first=True)
        self.rnn_proj = nn.Linear(rnn_hidden, chs[3])
        self.dec = nn.ModuleList([_UpBlock(chs[i], chs[i - 1], chs[i - 1])
                                  for i in range(3, 0, -1)])
        self.mask = nn.Conv2d(chs[0], 1, (1, 5), padding=(0, 2))

    def forward(self, x):                       # [B, T] @ 16 kHz
        B, T = x.shape
        window = self.window.to(x.device)
        spec = torch.stft(x, self.n_fft, self.hop, window=window,
                          return_complex=True)              # [B, F, T']
        mag = spec.abs().transpose(1, 2)                    # [B, T', F]
        log_mag = torch.log1p(mag)
        erb = torch.einsum("btf,ef->bte", mag, self.erb_mat.to(x.dtype))   # [B, T', E]
        erb_bins = torch.einsum("bte,ef->btf", erb, self.erb_mat.to(x.dtype))  # back to bins
        feat = torch.stack([log_mag, erb_bins], dim=1)                # [B, 2, T', F]
        h = self.inp(feat)
        skips = []
        for i in range(4):
            h = self.enc[i](h)
            skips.append(h)
            if i < 3:
                h = self.down[i](h)
        # recurrent context over time, frequency mean-pooled (broadcast back)
        b, c, t, f = h.shape
        y = self.norm(h.mean(dim=-1)).permute(0, 2, 1)
        y, _ = self.rnn(y)
        y = self.rnn_proj(y).permute(0, 2, 1)
        h = h + y.unsqueeze(-1)
        for i, up in enumerate(self.dec):
            h = up(h, skips[2 - i])
        mask = torch.sigmoid(self.mask(h)).squeeze(1)       # [B, T', F]
        enh = spec * mask.transpose(1, 2)
        return _istft(enh, T, window, self.n_fft, self.hop)


class DTLN(nn.Module):
    """DTLN-style two-stage LSTM masking (16 kHz, causal in time, ~0.5M params)."""

    def __init__(self, n_fft: int = 512, hop: int = 128, hidden: int = 196):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        n_freq = n_fft // 2 + 1
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.rnn1 = nn.LSTM(n_freq, hidden, batch_first=True)
        self.mask1 = nn.Linear(hidden, n_freq)
        self.rnn2 = nn.LSTM(n_freq * 2, hidden, batch_first=True)
        self.mask2 = nn.Linear(hidden, n_freq)

    def forward(self, x):                       # [B, T] @ 16 kHz
        B, T = x.shape
        window = self.window.to(x.device)
        spec = torch.stft(x, self.n_fft, self.hop, window=window,
                          return_complex=True).transpose(1, 2)  # [B, T', F]
        mag = spec.abs()
        # stage 1: mask noisy magnitude, reuse noisy phase (all tensors [B, T', F])
        m1 = torch.sigmoid(self.mask1(torch.relu(self.rnn1(mag)[0])))
        enh1 = spec * m1
        mag1 = enh1.abs()
        # stage 2: mask again from [noisy_mag, enh1_mag], reuse enh1 phase
        m2 = torch.sigmoid(self.mask2(torch.relu(self.rnn2(torch.cat([mag, mag1], -1))[0])))
        enh2 = enh1 * m2
        return _istft(enh2.transpose(1, 2), T, window, self.n_fft, self.hop)


# registry hookup (avoids circular import: archs.py passes its register decorator)
_MODELS = {"gtcrn_tiny": (GTCRNTiny, 16000), "dtln": (DTLN, 16000)}


class GTCRN48(GTCRNTiny):
    """Fullband 48 kHz variant: n_fft 2048, 72 ERB bands, native_sr 48000."""

    def __init__(self, width: int = 12, rnn_hidden: int = 64):
        super().__init__(width=width, rnn_hidden=rnn_hidden,
                         n_fft=2048, hop=512, n_erb=72)


class BWENet48(nn.Module):
    """Bandwidth-extension branch (C): noisy 48 kHz + dtln lowband -> fullband.
    NOTE: dual-input model — the app needs a composite engine (dtln_v1 -> bwe);
    it is not a drop-in single-input LocalModelEngine."""

    def __init__(self, width: int = 16, rnn_hidden: int = 64):
        super().__init__()
        self.n_fft, self.hop = 2048, 512
        self.register_buffer("window", torch.hann_window(2048), persistent=False)
        n_freq = 1025
        self.register_buffer("erb_mat", _erb_groups(n_freq, 72), persistent=False)
        chs = [width, width * 2, width * 4]
        self.inp = nn.Conv2d(2, chs[0], (1, 5), padding=(0, 2))
        self.enc = nn.ModuleList([_ConvBlock(chs[i], chs[i]) for i in range(3)])
        self.down = nn.ModuleList([nn.Conv2d(chs[i], chs[i + 1], (1, 2), stride=(1, 2))
                                   for i in range(2)])
        self.norm = nn.GroupNorm(1, chs[2])
        self.rnn = nn.GRU(chs[2], rnn_hidden, batch_first=True)
        self.rnn_proj = nn.Linear(rnn_hidden, chs[2])
        self.dec = nn.ModuleList([_UpBlock(chs[i], chs[i - 1], chs[i - 1])
                                  for i in range(2, 0, -1)])
        self.mask = nn.Conv2d(chs[0], 1, (1, 5), padding=(0, 2))

    def forward(self, x, low):
        window = self.window.to(x.device)
        spec_n = torch.stft(x, self.n_fft, self.hop, window=window,
                            return_complex=True).transpose(1, 2)
        spec_l = torch.stft(low, self.n_fft, self.hop, window=window,
                            return_complex=True).transpose(1, 2)
        mag_n, mag_l = spec_n.abs(), spec_l.abs()
        erb_n = torch.einsum("btf,ef->bte", mag_n, self.erb_mat.to(x.dtype))
        erb_l = torch.einsum("btf,ef->bte", mag_l, self.erb_mat.to(x.dtype))
        feat = torch.stack([torch.log1p(erb_n), torch.log1p(erb_l)], dim=1)
        h = self.inp(feat)
        skips = []
        for i in range(3):
            h = self.enc[i](h); skips.append(h)
            if i < 2: h = self.down[i](h)
        b, c, t, f = h.shape
        y = self.norm(h.mean(dim=-1)).permute(0, 2, 1)
        y, _ = self.rnn(y)
        y = self.rnn_proj(y).permute(0, 2, 1)
        h = h + y.unsqueeze(-1)
        for i, up in enumerate(self.dec):
            h = up(h, skips[1 - i])
        mask = torch.sigmoid(self.mask(h)).squeeze(1)
        mask_bins = torch.einsum("bte,ef->btf", mask, self.erb_mat.to(x.dtype))
        enh = spec_n * mask_bins
        return torch.istft(enh.transpose(1, 2), n_fft=self.n_fft, hop_length=self.hop,
                           window=window, length=x.shape[-1])


_MODELS["gtcrn_48"] = (GTCRN48, 48000)
_MODELS["bwe"] = (BWENet48, 48000)


def register_all(register):
    for name, (cls, native_sr) in _MODELS.items():
        register(name, native_sr=native_sr)(cls)
