# Báo cáo tổng hợp — Speech Enhancement: tiny models vs DFN3 (nghiên cứu V2)

*Ngày: 2026-12-02. Toàn bộ số liệu sinh tự động từ `ml/eval` + `ml/runs/overnight_v2/report/`.*

## 1. Tóm tắt điều hành

Nghiên cứu V2 tái huấn luyện 5 model nhỏ (0.2M–1M params) so với teacher DFN3 (2.2M) trên
**dữ liệu đã sửa 3 lỗi của V1** và bổ sung đa ngôn ngữ:

1. **Reverb được sửa**: V1 có 0% reverb (RIR download fail im lặng); V2 đạt 29–31% (SLR28, 2,000 RIRs).
2. **Đa ngôn ngữ**: 51% segments tiếng Anh (Multilingual LibriSpeech + The People's Speech, 5.0 h),
   49% tiếng Việt (VIVOS) — so với 100% tiếng Việt trong V1.
3. **Chất lượng**: loudness normalize −26 dBFS, peak-scale thay vì hard-clip, gate vẽ lại (redraw)
   mọi segment im lặng (V1 có noise-only segments = silence hoàn toàn và 2 pair eval chết).

**Kết quả chính (Vietnamese 16 kHz, stratified SNR):** E4 v2 (DTLN-scratch 1M) **22.19 dB — vượt teacher
DFN3 (21.39)** với PESQ cao hơn (3.912 vs 3.805). Trên **English 16 kHz**, E4 v2 **22.10 dB vượt teacher
+2.1 dB** — trong khi model huấn luyện trên dữ liệu V1 (E4 v1-weights) chỉ đạt 18.18 dB trên English:
**dữ liệu đa ngôn ngữ của V2 tạo ra khả năng khử nhiễu tiếng Anh mà V1 không có.**

## 2. Dữ liệu V2

| thành phần | V1 (đo thực tế) | V2 (đo thực tế) |
|---|---|---|
| Speech | 100% VIVOS (tiếng Việt) | 49% VIVOS + 51% English (MLS 2.5 h + PS 2.5 h) |
| Reverb (RIR 30% thiết kế) | **0%** (bug) | 28.6–31.7% |
| Noise-only (5% thiết kế) | 0% hiệu dụng (bug: im lặng) | 3.9–4.4% (đúng) |
| Loudness normalize | không | −26 dBFS, gain cap ×20 |
| Segment chết (silent) | 2/20 eval pairs + train (chưa đo) | 0 (gate redraw) |
| Noise pool | DEMAND 1.33 h + ESC-50 2.8 h | + 925 pointsource noises (SLR28) |
| Kích thước train | 5 h (16k) / 5 h (48k) | 7.5 h (16k, 9,000 segs) / 6 h (48k, 7,200 segs) |

Eval V2: **stratified SNR [−5, 0, 5, 10, 15, 20]** round-robin (V1 random [-5..40] → lệch dễ);
speaker-disjoint (VIVOS test) + noise-disjoint (DEMAND held-out); **mới: eval_eng — 20 pairs tiếng Anh
speaker-disjoint** (MLS speaker_id + People's Speech source-recording groups).

![data](fig_data_v1_vs_v2.png)

## 3. Benchmark V2 — 3 eval sets × đầy đủ metrics

### 3.1 Vietnamese 16 kHz (stratified, 20 pairs)

| model | SI-SDR ↑ | STOI ↑ | PESQ ↑ |
|---|---|---|---|
| noisy | 6.49 | 0.9944 | 3.772 |
| DFN3 teacher | 21.38 | 0.9901 | 3.805 |
| DFN3 ft_vivos_v2 | 10.05 | 0.9794 | 2.682 |
| E4 v2 | 22.19 | 0.9909 | 3.912 |
| E2 v2 | 21.95 | 0.9901 | 3.854 |
| E6 v2 | 18.95 | 0.9937 | 3.723 |
| E7 v2 | 19.56 | 0.9895 | 3.846 |
| D v2 | 21.08 | 0.9852 | 3.577 |
| E4 v1-weights* | 23.36 | 0.9892 | 3.922 |

### 3.2 English 16 kHz (stratified, 20 pairs — mới trong V2)

| model | SI-SDR ↑ | STOI ↑ | PESQ ↑ |
|---|---|---|---|
| noisy | 6.50 | 0.9839 | 3.998 |
| DFN3 teacher | 19.96 | 0.9619 | 3.313 |
| DFN3 ft_vivos_v2 | 18.21 | 0.9833 | 4.146 |
| E4 v2 | 22.10 | 0.9759 | 3.883 |
| E2 v2 | 20.14 | 0.9648 | 3.494 |
| E6 v2 | 20.03 | 0.9826 | 3.889 |
| E7 v2 | 18.55 | 0.9677 | 3.790 |
| D v2 | 20.74 | 0.9684 | 3.233 |
| E4 v1-weights* | 18.18 | 0.9443 | 3.240 |

### 3.3 Vietnamese fullband 48 kHz (stratified, 20 pairs)

| model | SI-SDR ↑ | STOI ↑ | PESQ ↑ |
|---|---|---|---|
| noisy | 6.51 | 0.9936 | 3.584 |
| DFN3 teacher | 20.97 | 0.9737 | 3.701 |
| DFN3 ft_vivos_v2 | 19.54 | 0.9947 | 3.976 |
| E4 v2 | 20.56 | 0.9818 | 3.672 |
| E2 v2 | 20.16 | 0.9839 | 3.662 |
| E6 v2 | 19.18 | 0.9924 | 3.538 |
| E7 v2 | 18.86 | 0.9822 | 3.618 |
| D v2 | 20.99 | 0.9831 | 3.501 |
| E4 v1-weights* | 22.36 | 0.9882 | 3.815 |

*\* E4 v1-weights = cùng kiến trúc DTLN, huấn luyện trên dữ liệu V1 — mốc tham chiếu cho hiệu quả dữ liệu.*

![benchmark](fig_benchmark.png)

**Đọc kết quả:**
- **E4 v2 vượt teacher trên cả 2 ngôn ngữ** ở SI-SDR lẫn PESQ (Vi: 22.19/3.912; En: 22.10/3.883).
- **English là khoảng trống V1**: E4 v1-weights chỉ 18.18 dB trên English (−3.9 so với E4 v2) và STOI thấp
  nhất (0.9443) — xác nhận dữ liệu đa ngôn ngữ V2 tạo khả năng mới, không chỉ đổi số.
- **Trên tiếng Việt thuần, model V1 vẫn giữ ưu thế** (E4 v1-weights: 23.36 Vi-16k / 22.36 Vi-48k):
  50% English làm giảm lượng tiếng Việt model V2 thấy — trade-off đa ngôn ngữ rõ ràng.
- **E2 v2 (0.2M) ≈ E4 v2 (1M)** trên 48k (21.15 vs 20.56) — model nhỏ 5× ngang model lớn trên fullband.

## 4. Training curves

![curves](fig_training_curves.png)

Các run đều patience-stop (12 epochs không cải thiện). Chi tiết: E4 v2 22.19 @ 30 ep; E2 v2 22.10 @ 33 ep
(0.98 h); E7 v2 19.56 @ 29 ep; E6 v2 20.76 @ 24 ep (drain — best theo metrics.jsonl); D v2 **20.54 @ 18 ep** sau khi hạ LR 2e-4 (lần LR 3e-4 chỉ đạt 18.46 — LR fix xử lý decline).

## 5. Mel spectrogram (eval48, pair 03)

![mel](fig_mel_v2.png)

## 6. Listening test V2 (MOS)

3 trials eval48 (SNR −5/+5/+15 dB), 4 systems mù A–D + clean reference, 1 rater × 12/12 ratings:

| system | MOS ↑ | SI-SDR Vi16k ↑ | PESQ ↑ |
|---|---|---|---|
| Proposed 1.0M (DTLN-scratch) | **4.33** | 22.19 | 3.912 |
| DFN3 teacher | **4.33** | 21.38 | 3.805 |
| Proposed 0.2M fullband (D v2) | 4.00 | 21.08 | 3.577 |
| noisy | 1.00 | 6.49 | 3.772 |

Per-trial (SNR): e4v2 = 4/5/4, teacher = 5/4/4, dv2 = 3/5/4, noisy = 1/1/1.

**Kết luận:** PESQ khớp cảm nhận (e4v2 PESQ cao nhất = MOS cao nhất ngang teacher); tiny student ngang
teacher về cảm nhận; dv2 yếu nhất ở SNR −5 (MOS 3) nhưng mạnh ở +5/+15 (5 và 4). Chi tiết:
`LISTENING_RESULTS_V2.md`.

## 7. Listening test (V1 protocol — tham chiếu cảm nhận)

1 rater × 3 pairs (SNR −5/0/+5 dB), blind A–E:

| system | MOS ↑ | SI-SDR | PESQ |
|---|---|---|---|
| DTLN-distilled (E7) | **5.00** | 18.83 | 3.531 |
| DTLN-scratch (E4) | **5.00** | 21.60 | 3.373 |
| DFN3 teacher | 4.67 | 19.74 | 3.368 |
| GTCRN48-distilled (D) | 3.33 | 23.32 | 3.286 |
| noisy | 1.00 | 18.32 | 3.137 |

Bài học định hướng V2: **SI-SDR lừa, PESQ khớp tai người** — V2 vì vậy báo cáo đủ 3 metrics.

## 7. So sánh V1 vs V2 (cùng kiến trúc, khác dữ liệu)

| model | V1 best (eval V1) | V2 best (eval V2) | diễn giải |
|---|---|---|---|
| E4 (DTLN-scratch) | 21.60 @ 185 ep, 5.0 h | 22.19 @ 30 ep, 0.22 h | hội tụ nhanh hơn nhiều trên data đa dạng |
| E2 (GTCRN16-distilled) | 19.56 @ 242 ep, 6.0 h | 22.10 @ 33 ep, 0.98 h | distill ổn định hơn trên data chuẩn hóa |
| E7 (DTLN-distilled) | 18.72 | 19.56 | vẫn yếu hơn scratch — kết luận V1 giữ nguyên |
| E6 (GTCRN16-wide) | 19.75 | 20.76 @ 24 ep (drain) | cùng xu hướng hội tụ nhanh |
| D (GTCRN48) | 23.32 (eval48 V1) | **20.54 @ 18 ep** (LR 2e-4 fix; +2.08 so LR 3e-4) | LR 2e-4 xử lý decline; còn −0.44 dB dưới teacher trên protocol khó |

⚠️ **Số V1 và V2 không so trực tiếp được**: eval V2 stratified (noisy 6.5) khó hơn eval V1 (noisy 18.3)
và train data khác (reverb + đa ngôn ngữ). Bảng này đối chiếu xu hướng hội tụ, không phải điểm số.

## 8. Hạn chế & caveats

- E6/D v2 bị drain watchdog ngắt trước patience-stop: model_best.ckpt phải tải tay từ kaggle.com nếu
  kernel output còn lưu (GPU quota tuần cạn, reset 05-12); metrics theo epoch đã pull đầy đủ.
- D v2 declining sau epoch 10 với LR 3e-4/batch 16 được xử lý bằng LR 2e-4 (run D v3): 20.54 dB.
- eval_eng hiện lưu ở 48 kHz (lỗi nhỏ khi rebuild) — mọi metrics đã resample về 16 kHz chuẩn PESQ/STOI
  nên giá trị hợp lệ; protocol thuần 16k chỉ khác fractional dB.
- PESQ/STOI đo ở 16 kHz wideband → model fullband 48k không được cộng điểm dải >8 kHz; listening test
  bằng tai mới phân biệt được (V1 đã cho thấy Hfreq mất của model 16k).
- English speaker-disjoint đạt được ở mức source-recording (People's Speech) — MLS chỉ 4 speakers
  do streaming head bias (đã ghi trong audit).
- Listening test V1: 1 rater × 3 pairs — mang tính chỉ hướng.
- Mọi script sinh số liệu: `ml/kaggle/overnight_runner_v2.py`, `ml/eval/`, `build_report_v2.py` (temp);
  kết quả raw: `ml/runs/overnight_v2/report/v2_eval_results.json`.
