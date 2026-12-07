# Listening test results (MOS, 1-5)

3 pairs (SNR -5 / 0 / +5 dB), 5 systems, 1 rater, 15/15 ratings. Blind labels, fixed seed.

| rank | system | MOS | SI-SDR | PESQ |
|---|---|---|---|---|
| 1 | DTLN-distilled (E7) | **5.00** | 18.83 | 3.531 |
| 2 | DTLN-scratch (E4) | **5.00** | 21.60 | 3.373 |
| 3 | DFN3 teacher | **4.67** | 19.74 | 3.368 |
| 4 | GTCRN48-distilled (D) | **3.33** | 23.32 | 3.286 |
| 5 | Noisy input | **1.00** | 18.32 | 3.137 |

## Per-pair scores

| pair | DTLN-distilled (E7) | DTLN-scratch (E4) | DFN3 teacher | GTCRN48-distilled (D) | Noisy input |
|---|---|---|---|---|---|
| pair07_snr+5dB | 5 | 5 | 5 | 4 | 1 |
| pair09_snr-5dB | 5 | 5 | 4 | 3 | 1 |
| pair18_snr+0dB | 5 | 5 | 5 | 3 | 1 |

## Findings

- **Human ranking reverses SI-SDR at the top**: GTCRN48-distilled has the best SI-SDR (23.32)
  but the worst MOS of the enhanced systems (3.33) - its residual noise bursts and artifacts
  are clearly audible. Both DTLN variants score perfect 5.0.
- **PESQ tracks perception; SI-SDR does not**: PESQ already ranked DTLN-distilled first (3.531)
  and GTCRN48 near-last (3.286). SI-SDR ranked GTCRN48 first. For model selection on this
  task, trust PESQ (+ listening) over SI-SDR.
- DFN3 teacher (4.67) is slightly below both DTLN students - consistent with its PESQ loss.
- Caveat: 1 rater x 3 pairs is indicative only, not a statistically valid MOS.