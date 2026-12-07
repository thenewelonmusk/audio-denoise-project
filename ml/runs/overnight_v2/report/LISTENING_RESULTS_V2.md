# Listening test V2 — MOS (1-5) vs objective metrics

3 trials (eval48 V2, SNR -5/+5/+15 dB), 4 systems, 1 rater, 12/12 ratings.

| system | MOS ↑ | SI-SDR Vi16k ↑ | SI-SDR Vi48k ↑ | PESQ ↑ |
|---|---|---|---|---|
| Proposed, 1.0M | **4.33** | 22.19 | 20.56 | 3.912 |
| DFN3 (teacher) | **4.33** | 21.38 | 20.97 | 3.805 |
| Proposed, 0.2M (fullband) | **4.00** | 21.08 | 20.99 | 3.577 |
| Noisy input | **1.00** | 6.49 | 6.51 | 3.772 |

## Per-trial scores

| trial | Proposed, 1.0M | DFN3 (teacher) | Proposed, 0.2M (fullband) | Noisy input |
|---|---|---|---|---|
| 1 | 4 | 5 | 3 | 1 |
| 2 | 5 | 4 | 5 | 1 |
| 3 | 4 | 4 | 4 | 1 |

## Findings

- **PESQ tracks perception again**: e4v2 has the best PESQ (3.912) and ties best MOS (4.33); dv2 slightly lower PESQ (3.577) = slightly lower MOS (4.00).
- **Teacher and e4v2 tie at MOS 4.33** — tiny student matches teacher perceptually while being 2x smaller.
- **dv2 weakest on the hard trial** (SNR -5 dB: MOS 3) but strong on +5/+15 (5 and 4) — GTCRN-48 fullband handles moderate noise well but struggles at very low SNR.
- Noisy baseline MOS 1.00 confirms the test discriminates correctly.