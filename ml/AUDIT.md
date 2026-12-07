# Audit — pipeline huấn luyện/thử nghiệm speech enhancement (V1 + V2)

**What this repo does:** Train + evaluate tiny denoising models (GTCRN/DTLN, 0.2–1M params) vs DFN3
trên Kaggle T4, qua 2 runner tự-chứa (`overnight_runner.py` v1, `overnight_runner_v2.py` v2), với
eval SI-SDR/STOI/PESQ trên các eval set đóng băng. Load giả định: 1 user, 2 Kaggle slots song song,
job chạy hàng giờ (train) và vài phút (eval). Files đọc toàn vẹn: `overnight_runner{,_v2}.py`,
`training/archs_tiny.py`, `training/losses.py`, `kaggle/eval48_all.py`, `kaggle/benchmark_multilang.py`,
`kaggle/eval48_full.py`, `eval/eval_full.py`, `eval/listening_samples.py`, 6 notebooks verify.
Một số phát hiện dựa trên bằng chứng thực nghiệm đã chạy trong project (D v3, eval48 v2, jobs).

## Must fix

**1. SI-SDR loss thưởng cho output "im lặng có hình giọng" — nguồn sụp đổ D v3**
(`kaggle/overnight_runner_v2.py:L1087-1092`, `training/losses.py:L68-74`)
- **What this is:** Loss chính = `-(10log10(proj²) − 10log10(noise²))` với proj = α·target (projection lên clean).
- **Problem:** Loss scale-invariant: nếu model xuất `est = c·target` với c ≪ 1 (tín hiệu im lặng nhưng đúng
  hình), `noise = est − proj ≈ 0` → loss → −∞. mrstft (0.3×, L1 magnitude) chặn được ở mức hữu hạn nên
  không thắng nổi. Thực nghiệm: D v3 (LR 2e-4, batch 16) hội tụ vào mask ≈ 0.0038 trên ~96% bins —
  output im lặng nhưng SI-SDR eval 20.54 dB (local 40.78/pair). Model "học" exploit metric chứ không khử nhiễu.
- **Fix:** thêm ràng buộc năng lượng vào loss (ví dụ `+ λ·(log(RMS_est/RMS_tgt))²`, λ ~ 0.05–0.1) hoặc chuẩn
  hóa SI-SDR trên est unit-power cộng L1 magnitude riêng. Đồng thời **log RMS ratio (est/noisy) vào
  metrics.jsonl mỗi epoch** để bắt sớm dạng suy biến này.
- **If we skip it:** các run sau vẫn có thể sụp đổ kiểu này "ngầm" và bảng SI-SDR tiếp tục nói dối.

**2. `eval_student` không bao giờ gọi `student.eval()`** (`overnight_runner_v2.py:L1107`)
- **Problem:** eval chạy ngay sau vòng train mà model còn ở chế độ train. Hiện tại GroupNorm không có
  running stats và không có dropout nên vô hại — nhưng bất kỳ arch nào thêm dropout/batchnorm sau này
  sẽ cho eval sai ngay mà không ai nhận ra.
- **Fix:** `student.eval()` đầu `eval_student()`; `student.train()` lại khi vào epoch mới (đã có).

**3. `arch.json` không được runner ghi → `training/export.py` crash + cell export trong notebooks crash**
(`training/export.py:L42`, `notebooks/verify/*.ipynb` export cell)
- **Problem:** `export.py` đọc `run/arch.json` để lấy arch/native_sr/config — runner (cả v1 lẫn v2) không
  ghi file này (xác nhận qua các run đã pull: chỉ có metrics.jsonl, result.json, model_*.ckpt,
  eval_per_file.json). Export app-format cho model v2 sẽ ném `FileNotFoundError`.
- **Fix:** runner ghi `arch.json` ngay đầu `phase_train` (arch name, native_sr, config {width/hidden}).
  Hoặc export.py fallback suy ra từ `result.json` (student/targets/sr).

**4. `benchmark_multilang.py`: students 16 kHz được feed thẳng audio 48 kHz** (`:L438-446`)
- **Problem:** eval pairs sinh ở 48 kHz (`SEG = 6.0*48000`), rồi `est = net(noisy48)` cho mọi student —
  không resample theo native_sr. LSTM/DTLN 16 kHz nhìn phổ sai tần số → kết quả vô nghĩa. Thêm 3 bug đã
  ghi nhận trước đó (importlib scope, shape mismatch, enhance_df3 signature) → file chưa từng chạy đúng.
- **Fix:** resample theo `native_sr` của từng student (giống `eval48_all.py:L146-149`) — hoặc xóa file này
  vì eval_eng của V2 đã thay thế vai trò đó.

**5. `eval/eval_full.py` crash khi PESQ trả None** (`:L196`, `:L210`)
- **Problem:** PESQ trả None trên pair im lặng/quá ngắn (đã gặp: eval48 có 2 pair chết). Format
  `{pe:>8.3f}` và `{row['pesq']:.3f}` sẽ ném TypeError giữa bảng. Fix tạm chỉ áp dụng ở bản temp,
  repo vẫn lỗi.
- **Fix:** fmt helper `f"{v:>{w}.{p}f}" if v is not None else "—".rjust(w)` (đã có sẵn trong bản temp).

**6. `kaggle/eval48_full.py`: inline GTCRN 16 kHz dùng cấu hình 48 kHz + không resample** (`:L122-165`)
- **Problem:** class GTCRN inline với `n_fft=2048, hop=512, n_erb=72` cho mọi tên chứa "gtcrn" — trong khi
  GTCRN16 train với `n_fft=512, hop=256, n_erb=56`. Load được (params không phụ thuộc STFT) nhưng feature
  hoàn toàn khác. DTLN cũng được feed 48 kHz trực tiếp. `MODELS_OUT = eval_students` (đường dẫn không tồn
  tại) nên students bị skip lặng lẽ — chỉ teacher được eval, che mất bug.
- **Fix:** xóa inline classes, dùng `training.archs.build` (đã verify khớp runner cho cả 16k/48k) + resample
  theo native_sr, hoặc xóa file vì trùng `eval48_all.py`.

**7. Race khi chạy 2 `--phase data` song song làm hỏng cache**
- **Problem:** quan sát thực tế: 2 process `--phase data` cùng sống sau retry — cả hai stream DEMAND/ghi
  chung cache (vivos.zip, demand_train, rirs_noises.zip). Kết quả: zip 0-byte, extract dang dở, phải dọn
  tay. Các `pkill -f 'phase data'` sau đó còn giết nhầm job mới.
- **Fix:** lock file `WORK/.phase_data.lock` (tạo nếu chưa có, exit nếu có); kill job cũ theo `job_kill`
  thay vì pkill pattern trùng với job mới.

## Should fix

**8. Drain/max-hours → `result.json` không được ghi, mất trạng thái run** (`overnight_runner_v2.py:L1184+`)
- **Problem:** `result.json` chỉ ghi sau khi vòng train kết thúc. Drain SIGKILL (E6 @ep24, D @ep17) làm mất
  trạng thái tổng hợp — best chỉ còn suy ra từ metrics.jsonl. Thêm nữa: lưu `model_N.ckpt` mọi epoch tốn
  ~0.8–4 MB × N (E4 v2: 120 MB/run).
- **Fix:** ghi `result.json` cập nhật mỗi epoch (best_so_far, epochs_done, hours), và chỉ giữ
  `model_best.ckpt` + `model_last.ckpt` thay vì mọi epoch.

**9. Loudness gain cap ×20 kéo nền nhiễu của nguồn gần-im lặng lên** (`_mix`, v2)
- **Problem:** nguồn clean RMS ~0.001 được nhân 20 → speech vẫn yếu hơn chuẩn nhiều → SNR thực tế lệch
  target (noise scale theo RMS clean đã normalize).
- **Fix:** reject nguồn có `c_rms < 0.005` (cần gain > 10) thay vì cap — giữ chất lượng phổ SNR đúng thiết kế.

**10. Streaming head bias: MLS chỉ 4 speakers trong cache 2.5 h**
- **Problem:** `ds.shuffle(buffer_size=5000)` đổ đầy buffer từ đầu stream (MLS sắp theo speaker/book) →
  761 utts chỉ 4 speakers. Eval speaker-disjoint của MLS gần như vô nghĩa (đã ghi trong audit).
- **Fix:** lấy theo shard (`.shard()` hoặc data_files theo nhóm) hoặc buffer lớn hơn + skip theo bước nhảy;
  People's Speech (123 nhóm source-recording) đã đủ tốt nên chỉ cần ghi rõ hạn chế MLS.

**11. Thiếu notebook tái lập cho V2** (`notebooks/verify/`)
- **Problem:** 6 notebooks chỉ phủ V1 (reproduce đúng protocol gốc kể cả bug — có chủ đích). Nghiên cứu V2
  (đa ngôn ngữ + reverb + gates) chưa có notebook nào → user muốn tự kiểm chứng V2 sẽ phải đọc runner.
- **Fix:** thêm `06_dataset_v2_recreation.ipynb` + `07_E4_v2.ipynb` (2 notebook đủ cho đường kiểm chứng chính).

**12. `eval_eng` được ghi ở 48 kHz thay vì 16 kHz thiết kế** (`recache_eng.py`)
- **Problem:** script rebuild eval_eng lưu `noisy.astype("float16")` ở 48 kHz (không qua `to16k`). Metrics đã
  resample mọi nơi nên giá trị hợp lệ, nhưng protocol ghi trong docs là 16 kHz → lệch chuẩn mô tả.
- **Fix:** downsample 48k→16k khi ghi (1 dòng `resample_poly`).

## Nice to have

**13. `training/export.py` note trỏ `config.json` không tồn tại** (`:L52`) — notes nói "see
training_run/config.json for the full invocation" nhưng runner không ghi config.json → dead reference
trong metadata app. Ghi config.json (argparse namespace) hoặc sửa note.

**14. Trùng lặp inline arch ở 3 chỗ** — runner (2 class mỗi sr) + `eval48_full.py` + `eval48_all.py` +
`archs_tiny.py`. Chỉ `archs_tiny` là source of truth được verify khớp. Xóa inline ở 2 file eval
(`eval48_all.py` đã resample đúng nhưng vẫn inline class).

## Verdict

Pipeline đúng hướng và phần lớn bug dữ liệu đã sửa có kiểm chứng (reverb, noise-only, silent gates,
pesq signature, stratified eval). **Ưu tiên số 1 (loss scale-invariance) và số 3 (arch.json/export)**:
hai thứ này vừa làm hỏng kết quả vừa chặn đường xuất model ra app. Tiếp theo số 5–6 (hai file eval
sẽ cho số rác nếu ai chạy lại).

## Lean

- Xóa `kaggle/benchmark_multilang.py` (~520 dòng, chưa từng chạy đúng, đã bị eval_eng thay thế).
- Xóa inline GTCRN/DTLN trong `eval48_full.py` + `eval48_all.py` (~200 dòng trùng).
- Gộp 2 file eval48 thành 1 script dùng `training.archs.build`.

## Not checked

- `ml/eval/{manifest,metrics,runner}.py` + adapters (lớp tích hợp app) — chưa đọc.
- `training/ssm.py` (Mamba — thí nghiệm đã thất bại, không đọc kỹ).
- `training/train.py` + `dataset.py` (local trainer khác runner) — chỉ lướt.
- Chạy thật 6 notebooks trên Kaggle (mới compile-validate; cell export lỗi arch.json đã xác nhận bằng đọc).
- Hành vi torch 2.8 vs 2.11 trên CPU (nghi vấn liên quan D v3 nhưng chưa chứng minh).
