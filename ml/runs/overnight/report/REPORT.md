# Overnight experiment report

## Data audit
```json
{
  "vivos_train": 11660,
  "vivos_test": 760,
  "vieneu": 9668,
  "demand_train_clips": 400,
  "demand_eval_clips": 150,
  "valid_counts": {
    "vivos_train": 11660,
    "vieneu": 0,
    "demand_train": 400,
    "demand_eval": 150,
    "esc50": 2000
  },
  "dropped_counts": {
    "vieneu": 9668
  },
  "dropped_examples": {
    "vieneu": [
      "vieneu_00059.wav",
      "vieneu_03066.wav",
      "1vieneu_00240.wav",
      "vieneu_00848.wav",
      "1vieneu_00193.wav"
    ]
  },
  "demand_train_hours": 1.33,
  "demand_eval_hours": 0.5,
  "rir_dir": null,
  "spot_checks": [
    {
      "file": "VIVOSSPK27_010.wav",
      "sr": 48000,
      "dur_s": 12.09,
      "silence_frac": 0.054
    },
    {
      "file": "VIVOSSPK27_045.wav",
      "sr": 48000,
      "dur_s": 9.19,
      "silence_frac": 0.047
    },
    {
      "file": "VIVOSSPK27_231.wav",
      "sr": 48000,
      "dur_s": 10.22,
      "silence_frac": 0.034
    }
  ]
}
```

**DFN3 teacher baseline (frozen eval pairs):** noisy 11.51 dB -> teacher 18.24 dB

## Runs

### bwe_clean_default (`bwe_clean_default`)

- params: 98.5K | epochs: 31 | hours trained: 0.44 | best eval SI-SDR: 16.937 dB

- best SI-SDR (from metrics.jsonl): 16.94 dB

### DTLN-scratch (E4) (`dtln_clean_default`)

- params: 1016.2K | epochs: 185 | hours trained: 5.02 | best eval SI-SDR: 20.097 dB

- best SI-SDR (from metrics.jsonl): 20.39 dB

### DTLN-distilled (E7) (`dtln_teacher_default`)

- params: 1016.2K | epochs: 30 | hours trained: 0.18 | best eval SI-SDR: 18.717 dB

- best SI-SDR (from metrics.jsonl): 18.72 dB

### gtcrn48_teacher_default (`gtcrn48_teacher_default`)

- params: 196.8K | epochs: 21 | hours trained: 2.29 | best eval SI-SDR: 20.985 dB

- best SI-SDR (from metrics.jsonl): 20.98 dB

### GTCRN-scratch (E1) (`gtcrn_clean_default`)

- best SI-SDR (from metrics.jsonl): 11.51 dB

### GTCRN-scratch highLR (E5) (`gtcrn_clean_lr1e3`)

- best SI-SDR (from metrics.jsonl): 11.51 dB

### GTCRN-distilled+pesq (E3) (`gtcrn_teacher_comb`)

- best SI-SDR (from metrics.jsonl): nan dB

### GTCRN-distilled (E2) (`gtcrn_teacher_default`)

- params: 196.8K | epochs: 242 | hours trained: 6.0 | best eval SI-SDR: 19.559 dB

- best SI-SDR (from metrics.jsonl): 19.56 dB

### GTCRN-distilled-wide (E6) (`gtcrn_teacher_w24`)

- params: 697.8K | epochs: 73 | hours trained: 4.56 | best eval SI-SDR: 19.752 dB

- best SI-SDR (from metrics.jsonl): 19.75 dB

## Comparison table (best held-out SI-SDR, protocol v3)

| model | params | best eval SI-SDR (dB) | notes |
|---|---|---|---|
| DFN3 (teacher, pretrained) | 2.2M | 18.24 | fullband 48 kHz, 120-epoch pretrain |
| noisy (no denoising) | - | 11.51 | reference |
| bwe_clean_default | 98.5K | 16.94 |  |
| DTLN-scratch (E4) | 1016.2K | 20.39 | scratch, clean targets |
| DTLN-distilled (E7) | 1016.2K | 18.72 |  |
| gtcrn48_teacher_default | 196.8K | 20.98 |  |
| GTCRN-scratch (E1) | ? | 11.51 | scratch, clean targets |
| GTCRN-scratch highLR (E5) | ? | 11.51 |  |
| GTCRN-distilled+pesq (E3) | ? | nan | distilled + pesq loss term |
| GTCRN-distilled (E2) | 196.8K | 19.56 | distilled from DFN3 labels |
| GTCRN-distilled-wide (E6) | 697.8K | 19.75 |  |
| tiny_unet (historical, paired_v2) | 0.06M | 7.29 | 3-epoch reference |

![eval](2_eval_si_sdr.png)

![comparison](3_final_comparison.png)

![per-file](4_per_file.png)
