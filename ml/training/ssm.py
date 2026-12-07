"""Pure-PyTorch Mamba-style block (selective SSM) — no CUDA dependency.

Faithful to Mamba-1's core at trial scale: input-dependent (Delta, B, C),
diagonal real A, causal conv, gated output, residual.

The selective scan is computed exactly in parallel with a chunked factorization
(simplified Mamba-2 SSD): within a chunk of K frames,

    h_t = exp(al_t) * (h_carry + cumsum_t(exp(-al_j) * u_j)),
    al = local cumsum of Delta_t * A,  u_j = Delta_j B_j x_j

which is exact for the recurrence h_t = exp(Delta_t A) h_{t-1} + Delta_t B_t x_t,
costs O(T*N), and never materializes a [T, T, N] tensor. Stability: delta is
clamped to (0, DT_MAX] and |A| <= A_MAX, so the per-chunk exponent range
K * DT_MAX * A_MAX stays far below fp32 overflow (K=64 -> e^51 worst case).

Caveats: real diagonal A cannot express oscillatory dynamics (Mamba-2's
multi-head complex A). Official mamba-ssm CUDA kernels are faster on Linux —
swap them in later if this architecture earns its place.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

DT_MAX = 0.02  # with CHUNK & A_MAX bounds the per-chunk exponent range
               # (CHUNK*DT_MAX*A_MAX = 5.1 nats) so the chunked cumsum stays
               # fp32-exact despite signed u (cancellation would otherwise
               # destroy small terms at ~50-nat ranges)
A_MAX = 8.0
CHUNK = 32


def selective_scan(x: torch.Tensor, delta: torch.Tensor, A: torch.Tensor,
                   Bp: torch.Tensor, Cp: torch.Tensor) -> torch.Tensor:
    """Exact parallel scan of h_t = exp(delta_t*A) h_{t-1} + delta_t*B_t*x_t,
    y_t = C_t . h_t.  x, delta: [B, T, N]; A: [N, S]; Bp, Cp: [B, T, S].

    All chunks' local cumsums run as one batched op; only the tiny inter-chunk
    carry chain (T/CHUNK steps) is sequential. Runs in fp32 even under autocast
    (the bounded exponentials exceed fp16 range)."""
    if torch.is_autocast_enabled():
        with torch.autocast(device_type=x.device.type, enabled=False):
            return selective_scan(x.float(), delta.float(), A.float(), Bp.float(), Cp.float())
    B, T, N = x.shape
    S = A.shape[1]
    n_chk = (T + CHUNK - 1) // CHUNK
    pad = n_chk * CHUNK - T
    u = delta.unsqueeze(-1) * Bp.unsqueeze(2) * x.unsqueeze(-1)   # [B, T, N, S]
    da = delta.unsqueeze(-1) * A                                  # [B, T, N, S] (<= 0)
    if pad:
        u = F.pad(u, (0, 0, 0, 0, 0, pad))
        da = F.pad(da, (0, 0, 0, 0, 0, pad))
    uc = u.view(B, n_chk, CHUNK, N, S)
    dac = da.view(B, n_chk, CHUNK, N, S)
    al = torch.cumsum(dac, dim=2)                                 # [B, C, K, N, S]
    P = torch.cumsum(torch.exp(-al) * uc, dim=2)                  # bounded: -al <= CHUNK*DT_MAX*A_MAX
    e_last = torch.exp(al[:, :, -1])                              # [B, C, N, S] chunk decay
    p_last = P[:, :, -1]
    h_enters = [x.new_zeros(B, N, S)]
    for c in range(n_chk):                                        # tiny carry chain
        h_enters.append(e_last[:, c] * (h_enters[-1] + p_last[:, c]))
    H = torch.stack(h_enters[:-1], dim=1)                         # [B, C, N, S]: state BEFORE each chunk
    h = torch.exp(al) * (H.unsqueeze(2) + P)                      # [B, C, K, N, S]
    h = h.view(B, n_chk * CHUNK, N, S)[:, :T]
    return torch.einsum("btns,bts->btn", h, Cp)


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2,
                 conv_kernel: int = 4, dt_rank: int | None = None):
        super().__init__()
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.dt_rank = dt_rank or max(1, d_model // 16)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv = nn.Conv1d(self.d_inner, self.d_inner, conv_kernel,
                              padding=conv_kernel - 1, groups=self.d_inner)  # causal
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))                    # A = -exp(A_log), |A| in (0, A_MAX]
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, T, D]
        B, T, _ = x.shape
        x_in, z = self.in_proj(x).chunk(2, dim=-1)
        x_in = F.silu(self.conv(x_in.transpose(1, 2))[..., :T].transpose(1, 2))  # causal

        dt, Bp, Cp = self.x_proj(x_in).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt)).clamp(max=DT_MAX) + 1e-6
        A = -torch.exp(self.A_log).clamp(max=A_MAX)                # [N, S]

        y = selective_scan(x_in, delta, A, Bp, Cp)
        y = y + self.D * x_in
        return self.out_proj(y * F.silu(z))


class BidirMambaLayer(nn.Module):
    """Mamba is causal; offline denoising wants future context too, so run one
    block over the sequence and one over the reversed sequence, sum residuals."""

    def __init__(self, d_model: int, **kwargs):
        super().__init__()
        self.fwd = MambaBlock(d_model, **kwargs)
        self.bwd = MambaBlock(d_model, **kwargs)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fwd(self.norm(x)) + self.bwd(self.norm(x).flip(1)).flip(1)
        return x + y
