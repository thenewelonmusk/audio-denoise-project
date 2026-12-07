# Final evaluation — eval48 (VIVOS test + DEMAND eval, 20 pairs (2 all-zero segments excluded -> 18 valid), 48 kHz)

Metrics: SI-SDR (48 kHz) | STOI (resampled to 16 kHz) | PESQ ITU P.862 wideband (resampled to 16 kHz)
Eval is speaker-disjoint (VIVOS test split) and noise-disjoint (DEMAND portion outside training cache).

| model | params | SI-SDR ↑ | STOI ↑ | PESQ ↑ |
|---|---|---|---|---|
| noisy (no processing) | — | 18.32 | 0.9767 | 3.137 |
| DFN3 (teacher) | 2.2M | 19.74 | 0.9731 | 3.368 |
| DTLN-scratch (E4) | 1.02M | 21.60 | 0.9708 | 3.373 |
| GTCRN48-distilled (D) | 0.20M | 23.32 | 0.9715 | 3.286 |
| GTCRN16-wide (E6) | 0.70M | 19.94 | 0.9717 | 3.256 |
| GTCRN16-distilled (E2) | 0.20M | 19.46 | 0.9696 | 3.282 |
| DTLN-distilled (E7) | 1.02M | 18.83 | 0.9718 | 3.531 |

## Notes

- **GTCRN48-distilled (0.20M)**: best SI-SDR (23.32, +3.58 over teacher) at 1/11 the teacher size.
- **DTLN-scratch (1.02M)**: best PESQ among 16 kHz students trained on clean targets.
- 16 kHz models lose HF >8 kHz (bandwidth limit) — visible in PESQ/STOI, not SI-SDR.
- STOI is nearly flat (~0.87) at these SNRs; SI-SDR and PESQ are the discriminating metrics.
- DTLN-distilled (E7) scores best PESQ (3.531) but lowest SI-SDR — teacher distillation shifted the
  trade-off toward perceptual quality; scratch DTLN (E4) is the better all-round model.

## Data quality note

- Pairs 01 and 12 of eval48 are all-zero segments (silent) - excluded from all
  metrics above (18 valid pairs). Root cause: gen48 segment sampler emitted
  empty VAD windows; the data audit counted files, not content.
- PESQ was unaffected (it rejects silent input -> None). SI-SDR/STOI averages
  over 20 pairs were uniformly depressed (~1.8 dB SI-SDR, ~0.10 STOI).
- Corrected summary: eval48_summary_valid18.json
