# BÁO CÁO SẢN PHẨM – HỆ THỐNG KHỬ NHIỄU GIỌNG NÓI BẰNG MÔ HÌNH AI NHỎ (`VDenoise 1.1`)

**TRƯỜNG ĐẠI HỌC CÔNG NGHỆ – ĐẠI HỌC QUỐC GIA HÀ NỘI**

**Học phần:** Trí tuệ nhân tạo (`UET.CS2046_6`) – **Nhóm 13**

**Tên đề tài:** Hệ thống Khử nhiễu Giọng nói bằng Mô hình AI Nhỏ (*AI Speech Enhancement & Denoising – VDenoise 1.1*)

**Danh sách thành viên thực hiện:**

* **Bùi Phạm Hải Anh** – Nhóm trưởng (Kiến trúc hệ thống, Pipeline Chunking/Overlap-Add, Tích hợp & Đo kiểm hiệu năng)

* **Hoàng Xuân Diệu** – Kỹ sư AI (Nghiên cứu kiến trúc, Fine-tuning DeepFilterNet3, Chưng cất tri thức GTCRN/DTLN)

* **Ngô Minh Đạt** – Kỹ sư Ứng dụng (Giao diện DAW Web Gradio & WebRTC Streaming, Giải mã đa định dạng Audio I/O, Trực quan hóa Spectrogram)

* **Đặng Huy Tú** – Kỹ sư Dữ liệu & QA (Chuẩn hóa tập dữ liệu tiếng Việt & tạp âm, Kiểm thử tự động `pytest`, Tài liệu)

## 1. Tổng quan hệ thống và các chức năng

**VDenoise 1.1** là ứng dụng khử nhiễu giọng nói vận hành hoàn toàn cục bộ trên máy tính cá nhân (*local-first* & *zero cloud dependency*), giải quyết bài toán làm sạch bản ghi âm thực tế trên các máy tính cấu hình phổ thông (CPU không bắt buộc GPU rời). Hệ thống được tổ chức tách bạch giữa **ứng dụng triển khai (`VDenoise1.1/`)** và **hạ tầng nghiên cứu – huấn luyện – đánh giá mô hình (`ml/`)**:

* **Xử lý tệp âm thanh ngoại tuyến đa định dạng (Offline File Enhancement):** Tiếp nhận các định dạng ghi âm phổ biến (`.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.wma`), tự động chuyển mã qua `FFmpeg`, trộn về đơn kênh (*Mono*) ở tần số lấy mẫu chuẩn $48\text{ kHz}$ (`float32`) và xuất ra một tệp `.wav` (`PCM_16`) sạch duy nhất.

* **Xử lý tệp thời lượng dài không giới hạn bộ nhớ (Memory-Safe Chunking & Overlap-Add):** Tự động phân tách tệp dài hơn $60\text{ giây}$ thành các phân đoạn $\le 60\text{ giây}$ có vùng đệm gối đầu $0.5\text{ giây}$ và tái tạo tín hiệu liên tục bằng cửa sổ làm mượt *Raised-Cosine (Hanning Cross-fade)* để loại bỏ tiếng lách cách tại biên nối.

* **Khử nhiễu luồng trực tiếp thời gian thực (Real-time WebRTC Microphone Streaming):** Thu âm trực tiếp từ microphone qua giao thức WebRTC độ trễ thấp (kèm dự phòng HTTP Chunk), hỗ trợ chuyển đổi đối chiếu trực tiếp A/B (*AI Khử nhiễu* vs *Bypass Âm gốc*), điều chỉnh tỷ lệ trộn *Dry/Wet Mix* ($0\%–100\%$) và duy trì trạng thái ngữ cảnh liên tục giữa các khung tín hiệu.

* **Kiến trúc đa mô hình cắm nóng (Pluggable Engine Registry):** Tự động quét thư mục `models/` bằng phân tích cú pháp tĩnh AST (*Abstract Syntax Tree*) mà không nạp trước thư viện PyTorch hay ONNX Runtime nặng nề, cho phép chuyển đổi tức thì giữa mô hình chính thức **`dfn3_ft_vivos_v1`** (tinh chỉnh tiếng Việt), **`dpdfnet2_48khz_hr`** (ONNX CPU), các mô hình chưng cất nhẹ (`dtln_v2`, `gtcrn48_v2`, `gtcrn_distilled_v2`), `DeepFilterNet2` và bộ lọc DSP đối chứng `MockDenoiseEngine`.

* **Trực quan hóa phổ tín hiệu và đo lường hiệu năng tức thời:** Cung cấp trình phát đối sánh trước/sau (Before/After), biểu đồ phổ tần số *STFT Magnitude Spectrogram* ($N_{\text{fft}} = 2048$, $\text{hop} = 512$, thang đo $-80\text{ dB}$ đến $0\text{ dB}$) cùng các chỉ số thời gian thực thi, hệ số thời gian thực `RTF`, cầu đo mức âm thanh *dBFS VU Bridge* và đỉnh bộ nhớ `Peak RSS RAM`.

## 2. Kiến trúc và thiết kế phần mềm

### 2.1. Kiến trúc phân tầng và phân tách Nghiên cứu – Triển khai

Hệ thống áp dụng nguyên lý tách biệt mối quan tâm (*Separation of Concerns*) giữa môi trường huấn luyện GPU (Kaggle/Colab) và ứng dụng suy luận CPU cục bộ:

```
audio-denoise-project/
├── VDenoise1.1/                 # Ứng dụng triển khai cục bộ (Production App)
│   ├── app.py                   # Tầng 1: Giao diện Web DAW Gradio (Offline & WebRTC Live Stream)
│   ├── run.bat                  # Script khởi chạy một chạm & tự động cài đặt .venv trên Windows
│   ├── requirements.txt         # Danh sách thư viện chuẩn hóa (PyTorch, DeepFilterNet, ONNX/DPDFNet, WebRTC)
│   ├── src/
│   │   ├── config.py            # Hằng số kiến trúc (SR=48000, CHUNK_MAX=60s, OVERLAP=0.5s)
│   │   ├── audio_io.py          # Tiền xử lý: Downmix Mono, Polyphase Resample, STFT Spectrogram, OLA
│   │   ├── pipeline.py          # Tầng 2: Điều phối toàn trình Offline & dọn tệp tạm (CT-04)
│   │   ├── webrtc_stream.py     # Tầng truyền tải WebRTC RTP độ trễ thấp cho luồng Microphone trực tiếp
│   │   ├── engine_interface.py  # Lớp trừu tượng AudioDenoiseEngine & EngineRegistry quét AST
│   │   ├── _libdf_compat.py     # Bộ tương thích toán học Pure-Python/SciPy cho libdf trên Python 3.12+
│   │   └── benchmark.py         # Đo RTF & lấy mẫu Peak RSS RAM đa luồng mỗi 50ms (CT-03)
│   ├── models/
│   │   ├── dfn3_vivos.py        # Bộ kết nối DFN3VivosEngine cho trọng số fine-tune tiếng Việt (Mặc định)
│   │   ├── dpdfnet_engine.py    # Bộ kết nối DPDFNetEngine (dpdfnet2_48khz_hr ONNX CPU runtime)
│   │   ├── dfn3.py              # Bộ kết nối DeepFilterNet3 baseline
│   │   ├── dfnet_engine.py      # Bộ kết nối DeepFilterNet2 baseline
│   │   ├── dtln_v2.py           # Bộ kết nối DTLN v2 siêu nhẹ (16 kHz)
│   │   ├── gtcrn48_v2.py        # Bộ kết nối GTCRN-48 v2 toàn dải (48 kHz)
│   │   ├── gtcrn_distilled_v2.py# Bộ kết nối GTCRN Distilled v2 siêu nhẹ (16 kHz)
│   │   ├── mock_engine.py       # Bộ lọc thông dải Butterworth 100Hz–7.5kHz đối chứng
│   │   └── models_registry.json # Danh bạ cấu hình và trạng thái các mô hình khả dụng
│   └── tests/                   # 18 ca kiểm thử tự động đơn vị & tích hợp (pytest)
└── ml/                          # Hạ tầng Dữ liệu, Huấn luyện, Chưng cất & Đánh giá (R&D Harness)
    ├── training/                # Kiến trúc mạng (archs, archs_tiny, ssm), losses, dataset, train, export
    ├── kaggle/                  # Pipeline huấn luyện/chưng cất tự động (overnight_runner v1 & v2, eval48)
    ├── eval/                    # Đánh giá tái lập theo dataset_hash (SI-SDR, STOI, PESQ, DNSMOS)
    ├── scripts/                 # Tạo tập đánh giá cặp (build_eval_set), kiểm thử khói (smoke_test)
    └── final_models/            # Trọng số đóng gói sẵn sàng triển khai (dfn3_ft_vivos_v1, v2)
```

### 2.2. Cơ chế xử lý tín hiệu thực tế trong phần mềm (`audio_io.py`, `pipeline.py`, `dfn3_vivos.py`, `dpdfnet_engine.py`)

Phần mềm giải quyết 4 bài toán kỹ thuật cốt lõi khi xử lý âm thanh đời thực trên máy cá nhân:

1. **Chuẩn hóa đầu vào đa định dạng & Nội suy đa pha (`transcode_to_wav_if_needed` & `resample_audio`):**

   * Các tệp nén (`.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`) được `FFmpeg` giải mã sang định dạng trung gian `PCM_16` đơn kênh $48\text{ kHz}$.

   * Với tệp `.wav` có tần số lấy mẫu khác $48\text{ kHz}$ (ví dụ $16\text{ kHz}$ hoặc $44.1\text{ kHz}$), `audio_io.py` sử dụng lọc nội suy đa pha *Polyphase Filtering* (`scipy.signal.resample_poly`) theo ước chung lớn nhất $\text{gcd}(f_{\text{in}}, 48000)$ nhằm giữ nguyên độ dài mẫu chính xác đến từng khung hình và tránh méo răng cưa (*aliasing*).

2. **Phân đoạn thông minh và Ghép nối Raised-Cosine Overlap-Add (`chunk_audio` & `reconstruct_audio_ola`):**

   * Khi tổng thời lượng $T > 60\text{ giây}$, tín hiệu được chia thành các khối $L_{\text{chunk}} = 60 \times 48000 = 2.880.000$ mẫu với bước nhảy $\text{hop} = L_{\text{chunk}} - L_{\text{overlap}}$ ($L_{\text{overlap}} = 0.5 \times 48000 = 24.000$ mẫu).

   * Tại vùng giao thoa $0.5\text{ giây}$ giữa hai khối liên tiếp, phần mềm áp dụng cặp cửa sổ bổ sung năng lượng bảo toàn biên độ:

     $$
     w_{\text{out}}[m] = \frac{1}{2}\left(1 + \cos\frac{\pi m}{L_{\text{overlap}}}\right), \quad w_{\text{in}}[m] = \frac{1}{2}\left(1 - \cos\frac{\pi m}{L_{\text{overlap}}}\right)
     $$

     Vì $w_{\text{out}}[m] + w_{\text{in}}[m] \equiv 1.0$ với mọi $m$, tín hiệu giọng nói được chuyển tiếp mượt mà tuyệt đối mà không bị sụt biên độ hay phát sinh tiếng nổ lách cách tại biên cắt.

3. **Xử lý luồng thời gian thực có trạng thái (`DFN3VivosStreamState` & `DPDFNetStreamState`):**

   * Với `DFN3VivosEngine`, hệ thống duy trì cửa sổ ngữ cảnh trượt `context_seconds = 1.0s` ghép `[history, x_new]` trước khi suy luận ở $48\text{ kHz}$ và trích xuất đúng $N$ mẫu cuối cùng trả về loa.

   * Với `DPDFNetEngine` (`dpdfnet2_48khz_hr`), bộ kết nối bọc trực tiếp `dpdfnet.StreamEnhancer` duy trì bộ đệm trạng thái ONNX nội tại theo từng khung $10\text{ ms}$, tự động đệm trái ở khung khởi tạo đầu tiên để bảo đảm độ dài mẫu đầu ra khớp tuyệt đối với từng khối đầu vào.

4. **Lớp tương thích toán học `_libdf_compat.py` và Nạp trễ đa động cơ (Lazy Loading):**

   * Để khắc phục việc thư viện Rust `libdf` chưa hỗ trợ sẵn gói cài đặt biên dịch cho Python 3.12+ trên Windows, nhóm xây dựng mô-đun `_libdf_compat.py` tái hiện chính xác toán học biến đổi STFT cửa sổ Vorbis/Sine bình phương, ngân hàng lọc ERB 32 băng tần và chuẩn hóa trung bình/đơn vị IIR (`scipy.signal.lfilter`).

   * `EngineRegistry` sử dụng phân tích cú pháp tĩnh `ast.parse()` để quét danh sách 8 động cơ trong `models/` khi khởi động giao diện, chỉ nạp PyTorch hoặc ONNX Runtime (`dpdfnet`) vào RAM khi người dùng thực sự chọn động cơ và nhấn chạy suy luận (`initialize()` kèm khóa đồng bộ `threading.Lock`).

## 3. Quy trình chuẩn bị dữ liệu và huấn luyện AI

### 3.1. Xây dựng tập dữ liệu tiếng Việt và kịch bản trộn nhiễu động

Để giải quyết khoảng trống của các mô hình mã nguồn mở vốn chỉ huấn luyện trên tiếng Anh, nhóm xây dựng bộ dữ liệu kết hợp giữa ngữ liệu giọng nói tiếng Việt chuẩn và tạp âm đời sống đa dạng:

* **Nguồn giọng nói sạch (Clean Speech):**

  * **VIVOS (Vietnamese Speech Corpus):** Nội suy nâng tần số (*upscale*) bộ dữ liệu VIVOS (hơn 11,000 câu tiếng Việt) từ $16\text{ kHz}$ lên $48\text{ kHz}$.

* **Nguồn tạp âm môi trường và dội phòng (Noise & RIR):**

  * **UrbanSound8K & ESC-50:** Các lớp tạp âm đô thị và sinh hoạt không dừng (tiếng còi xe, tiếng khoan/công trường, tiếng gõ bàn phím, tiếng mưa, tiếng điều hòa, tiếng trẻ em).

  * **DEMAND (48 kHz):** Tạp âm môi trường đa kênh chuẩn phòng thí nghiệm (văn phòng, quán cà phê, phương tiện giao thông, quảng trường) dùng cho cả huấn luyện và tập kiểm thử chuẩn hóa.

  * **Mô phỏng dội phòng (Reverberation – `P_REVERB = 0.3` ở bản `v2`):** Tích chập tín hiệu sạch với đáp ứng xung phòng (RIR) để kiểm chứng khả năng chống vang.

* **Cơ chế trộn nhiễu động (Dynamic On-the-Fly SNR Mixing) & Chống rò rỉ dữ liệu:**

  * Các tệp sạch và tệp nhiễu được chia tách nghiêm ngặt theo danh tính người nói (*speaker-disjoint*) giữa tập huấn luyện (`VIVOS-train`) và tập đánh giá (`VIVOS-test`).

  * Trong quá trình huấn luyện, tín hiệu nhiễu $n(t)$ được cắt ngẫu nhiên và điều chỉnh hệ số khuếch đại theo tỷ lệ tín hiệu trên nhiễu mục tiêu $\text{SNR}_{\text{dB}} \in [0, 5, 10, 15]\text{ dB}$:

    $$
    x_{\text{noisy}}(t) = s_{\text{clean}}(t) + \alpha \cdot n(t), \quad \alpha = \frac{\text{RMS}(s_{\text{clean}})}{\text{RMS}(n) \cdot 10^{\text{SNR}_{\text{dB}} / 20}}
    $$

  * Nhóm cũng phát hiện và khắc phục lỗi khuếch đại quá mức (*Loudness gain cap* $\times 20$) trên các đoạn gần im lặng bằng cách loại bỏ trực tiếp các đoạn có năng lượng gốc $\text{RMS}(s_{\text{clean}}) < 0.005$ để bảo đảm tỷ lệ SNR thực tế khớp chính xác với thiết kế.

### 3.2. Quy trình tinh chỉnh (Fine-tuning) mô hình triển khai chính thức `dfn3_ft_vivos_v1`

Thay vì huấn luyện từ đầu đòi hỏi hàng nghìn giờ âm thanh, nhóm áp dụng chiến lược **Tinh chỉnh có kiểm soát (Controlled Fine-tuning)** từ trọng số tiền huấn luyện của **DeepFilterNet3** (\~2.3M tham số) trên GPU CUDA (Google Colab / Kaggle T4):

* **Cấu hình huấn luyện (`dfn3_ft_vivos_v1`):**

  * **Dữ liệu:** 3,000 cặp trộn động mỗi epoch từ `VIVOS-train` + tạp âm `UrbanSound8K` ở tần số lấy mẫu $48\text{ kHz}$ đơn kênh.

  * **Siêu tham số:** Huấn luyện 8 epoch, tốc độ học khởi tạo $\text{lr} = 10^{-4}$ (nhỏ hơn $10\times$ so với huấn luyện từ đầu để bảo toàn bộ trích xuất đặc trưng phổ phức của mô hình gốc mà chỉ điều chỉnh trọng số thích nghi với 6 thanh điệu và phụ âm xát tiếng Việt).

  * **Hàm mục tiêu (`df.loss.Loss`):** Kết hợp hàm mất mát phổ đa phân giải (*Multi-Resolution Spectral Loss* trên biên độ và phổ phức) cùng hàm mất mát dự đoán tỷ lệ tín hiệu trên nhiễu cục bộ (*Local SNR Loss*).

  * **Tiêu chí chọn Checkpoint:** Đánh giá định kỳ sau mỗi epoch trên tập kiểm thử độc lập gồm các người nói `VIVOS-test` chưa từng xuất hiện trong lúc huấn luyện; chọn checkpoint đạt đỉnh `SI-SDR` tại **epoch 7 (`model_7.ckpt.best`)**, nâng `SI-SDR` trên tập kiểm thử từ `17.51 dB` lên **`23.37 dB`**.

### 3.3. Quy trình Chưng cất tri thức (Knowledge Distillation) & Khắc phục lỗi suy biến hàm mất mát

Song song với nhánh tinh chỉnh `DeepFilterNet3`, nhóm xây dựng pipeline tự động (`overnight_runner.py` v1 và `overnight_runner_v2.py` v2) để nghiên cứu nén mô hình xuống quy mô siêu nhẹ ($0.2\text{M} – 1.0\text{M}$ tham số) trên Kaggle T4:

* **Cơ chế Chưng cất Phản hồi (Response-Based Knowledge Distillation):** Sử dụng mô hình `DeepFilterNet3` đóng băng trọng số làm mô hình giáo viên (*Teacher*) sinh ra tín hiệu sạch mục tiêu $\hat{y}_{\text{teacher}}$ từ đầu vào nhiễu $x_{\text{noisy}}$, sau đó huấn luyện các mô hình học sinh (*Student*: `GTCRN`, `GTCRN48`, `DTLN`) mô phỏng hành vi lọc phổ của giáo viên.

* **Phát hiện và giải quyết lỗi "Suy biến im lặng có hình giọng" (Scale-Invariance Collapse):**

  * Ở phiên bản thử nghiệm đầu tiên (`D v3`, `lr = 2e-4`, `batch = 16`), hàm mất mát chính sử dụng `SI-SDR` thuần túy kết hợp `0.3 × MR-STFT`:

    $$
    \mathcal{L}_{\text{SI-SDR}}(y, \hat{y}) = -10 \log_{10} \frac{\|\alpha y\|_2^2}{\|\hat{y} - \alpha y\|_2^2}, \quad \alpha = \frac{\langle \hat{y}, y \rangle}{\|y\|_2^2}
    $$

  * Do `SI-SDR` có tính chất **bất biến theo hệ số tỉ lệ** ($\mathcal{L}_{\text{SI-SDR}}(y, c \cdot \hat{y}) \equiv \mathcal{L}_{\text{SI-SDR}}(y, \hat{y})$ với mọi hằng số $c > 0$), mô hình đã khai thác kẽ hở toán học này bằng cách dự đoán mặt nạ biên độ cực nhỏ ($\approx 0.0038$ trên $96\%$ số bin tần số) — tạo ra đầu ra gần như im lặng hoàn toàn nhưng vẫn đạt `SI-SDR` đánh giá lên tới `20.54 dB`.

  * **Giải pháp khắc phục trong V2 (`overnight_runner_v2.py`):** Nhóm bổ sung thành phần phạt bảo toàn năng lượng RMS vào hàm mất mát tổng hợp và theo dõi chỉ số tỷ lệ biên độ $\text{RMS}(\hat{y}) / \text{RMS}(x_{\text{noisy}})$ qua từng epoch:

    $$
    \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{SI-SDR}}(y, \hat{y}) + 0.3\,\mathcal{L}_{\text{MR-STFT}}(y, \hat{y}) + \lambda \left(\log \frac{\text{RMS}(\hat{y}) + \epsilon}{\text{RMS}(y) + \epsilon}\right)^2, \quad \lambda \in [0.05, 0.1]
    $$

    Cơ chế này triệt tiêu hoàn toàn hiện tượng sụp đổ biên độ, giúp các mô hình chưng cất giữ nguyên âm lượng tự nhiên của giọng nói.

## 4. Kiến trúc và cơ chế hoạt động của các mô hình AI

Nhóm đã triển khai, tinh chỉnh và đối chứng 5 họ kiến trúc mạng nơ-ron sâu chuyên biệt cho bài toán xử lý tiếng nói thời gian thực trên giao diện:

### 4.1. DeepFilterNet3 (`dfn3_ft_vivos_v1` – Mô hình triển khai chính thức, \~2.3M tham số)

Hoạt động trực tiếp trên toàn dải tần $48\text{ kHz}$ với khung phân tích STFT $20\text{ ms}$ ($N_{\text{fft}} = 960$, bước nhảy $\text{hop} = 480$ mẫu $= 10\text{ ms}$), chia tách bài toán khử nhiễu thành hai tầng nối tiếp lấy cảm hứng từ sinh lý thính giác người:

1. **Tầng 1 – Ước lượng độ lợi băng tần ERB (ERB Gain Estimation):** Phổ công suất của $481$ bin tần số được nén qua ngân hàng lọc 32 băng tần *Equivalent Rectangular Bandwidth* (ERB) mô phỏng độ phân giải phi tuyến của ốc tai người (mịn ở tần số thấp chứa nguyên âm/thanh điệu, rộng ở tần số cao). Khối tích chập tách biệt chiều sâu (*Depthwise Separable Conv*) kết hợp mạng hồi quy **GRU** dự đoán 32 hệ số khuếch đại $G_{\text{ERB}} \in [0, 1]$ để triệt tiêu nhiễu nền dừng trên toàn dải phổ.

2. **Tầng 2 – Lọc sâu phức (Complex Deep Filtering):** Ở dải tần thấp và trung ($< 5\text{ kHz}$, nơi tập trung cấu trúc hài âm và *formant* tiếng Việt), mạng dự đoán bộ lọc FIR phức bậc $K = 5$ theo trục thời gian cho từng bin tần số:

   $$
   \hat{S}(t, f) = \sum_{k=0}^{K-1} W(t, f, k) \cdot X_{\text{ERB}}(t - k, f)
   $$

   Phép nhân phức đồng thời hiệu chỉnh cả **biên độ** lẫn **góc pha**, giúp khôi phục các âm tiết bị nhiễu biến thiên (tiếng gõ phím, còi xe) che khuất mà các bộ lọc mặt nạ biên độ thông thường không làm được.

### 4.2. DPDFNet2 48kHz HR (`dpdfnet2_48khz_hr` – Mô hình ONNX Real-Time, 2.58M tham số)

Là kiến trúc lai thế hệ mới kết hợp **Dual-Path RNN** và **DeepFilterNet2** (tệp mô hình ONNX `≈ 10.0 MB`) được nhóm tích hợp qua động cơ suy luận **ONNX Runtime CPU** (`models/dpdfnet_engine.py`):

- **Mở rộng bộ mã hóa DeepFilterNet2 với Dual-Path RNN nhân quả:** Tích hợp các khối DPRNN gồm nhánh *Intra-chunk* (hồi quy hai chiều Bi-GRU quét dọc trục tần số) và nhánh *Inter-chunk* (hồi quy một chiều GRU quét dọc trục thời gian) vào trước tầng hợp nhất đặc trưng, sử dụng khung biến đổi STFT với cửa sổ **20 ms** (bước nhảy **10 ms**).

- **Tối ưu hóa triển khai CPU không phụ thuộc PyTorch:** Thực thi trực tiếp trên đồ thị tính toán ONNX tối ưu hóa cho tập lệnh CPU (`AVX2`/`AVX-512`), kết hợp cơ chế giới hạn mức suy giảm nhiễu (`attn_limit_db = 12.0 dB`) nhằm duy trì độ tự nhiên của giọng nói và giảm thiểu méo âm học trong giao tiếp thời gian thực.

### 4.3. GTCRN & GTCRN48 (*Grouped Temporal Convolutional Recurrent Network* – 196.8K / 697.8K tham số)

Là kiến trúc siêu nhẹ thiết kế cho thiết bị biên, kết hợp hiệu quả của mạng tích chập và mạng hồi quy:

* **Phân tách dải tần & Tích chập nhóm (Sub-band & Grouped Conv):** Chia phổ STFT thành các nhóm kênh nhỏ và dùng tích chập nhóm (*Grouped Convolution*) kết hợp hoán vị kênh (*Channel Shuffle*) để giảm $70\%$ số phép tính nhân-cộng (MACs).

* **Khối hồi quy hai chiều Tần số – Thời gian (DPGRNN – *Dual-Path Grouped RNN*):** Một nhánh GRU quét dọc trục tần số trong từng khung hình (nắm bắt mối liên kết giữa tần số cơ bản $F_0$ và các hài âm bậc cao của thanh điệu), nhánh GRU thứ hai quét dọc trục thời gian (theo dõi diễn biến âm tiết). Phiên bản **`gtcrn48`** mở rộng ngân hàng lọc lên $N_{\text{fft}} = 2048, \text{hop} = 512, 72\text{ băng ERB}$ để xử lý trực tiếp âm thanh $48\text{ kHz}$ chỉ với **196.8K tham số**.

### 4.4. DTLN (*Dual-Signal Transformation LSTM Network* – 1,016.2K tham số)

Mô hình kết hợp song song hai miền biểu diễn tín hiệu thông qua hai lõi xử lý nối tiếp:

* **Lõi 1 (Miền phổ biên độ STFT):** Nhận phổ biên độ $|X(t, f)|$, đưa qua hai tầng LSTM xếp chồng để dự đoán mặt nạ biên độ $M_1(t, f)$, sau đó kết hợp với pha gốc $\angle X(t, f)$ biến đổi ngược iSTFT về miền thời gian.

* **Lõi 2 (Miền đặc trưng học được trên sóng âm):** Sử dụng tầng tích chập 1D mã hóa trực tiếp sóng âm trung gian sang không gian tiềm ẩn, lọc qua hai tầng LSTM thứ hai để hiệu chỉnh thông tin pha và tái tạo sóng âm đầu ra.

### 4.5. Tiny U-Net & Mamba-SSM (Các mô hình đối chứng kiến trúc)

Nhóm cũng xây dựng bộ khung chuẩn hóa trong `training/archs.py`, `archs_tiny.py` và `ssm.py` để đối chứng hai hướng kiến trúc bổ sung: **Tiny U-Net** (kiến trúc mã hóa – giải mã đối xứng trên ảnh phổ STFT) và **Mamba State-Space Model** (mô hình không gian trạng thái tuyến tính theo thời gian).

## 5. Kết quả thực nghiệm, kiểm thử và phân tích kỹ thuật

Mọi phép đo định lượng đều tuân thủ nguyên tắc: **chỉ so sánh trực tiếp các mô hình đánh giá trên cùng mã băm tập dữ liệu (`dataset_hash`) và cùng phiên bản thước đo (`metric_version: v0.1`)**.

### 5.1. Đánh giá chất lượng âm học trên tập kiểm thử tiếng Việt (`dataset_hash: 7566155e0c0161ff`)

| Mô hình / Phiên bản | Kiến trúc & Ghi chú | `SI-SDR` (dB) $\uparrow$ | `STOI` $\uparrow$ | `PESQ torch loss` $\downarrow$ | `File-mode RTF` $\downarrow$ | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **`dfn3_ft_vivos_v1` (Triển khai chính)** | **DeepFilterNet3 tinh chỉnh tiếng Việt** | **17.0006** | **0.9192** | **1.5990** | **0.0195 – 0.0235** | 
| `dfn3` (Baseline gốc) | DeepFilterNet3 pretrained nguyên bản | 16.2266 | 0.9121 | 1.8847 | 0.5197 – 0.5848 | 
| `tiny_3ep` | Tiny U-Net huấn luyện 3 epoch | 7.2860 | 0.8553 | 2.7542 | 0.0056 | 
| `mamba_v2` | Kiến trúc Mamba-SSM thử nghiệm v2 | \-0.9030 | 0.6839 | 4.1598 | 0.0101 | 
| `mamba_v1` | Kiến trúc Mamba-SSM thử nghiệm v1 | \-10.0720 | 0.5625 | 4.5040 | 0.0091 | 

**Phân tích kết quả:**

* **`dfn3_ft_vivos_v1` vượt trội toàn diện so với bản gốc `dfn3`:** Cải thiện **`+0.7740 dB`** ở chỉ số tách nguồn `SI-SDR`, nâng độ rõ lời nói `STOI` lên **`0.9192`** (vượt ngưỡng mục tiêu $\ge 0.90$) và giảm sai số cảm nhận `PESQ torch loss` từ `1.8847` xuống **`1.5990`**.

* **Lý giải thất bại của nhánh Mamba-SSM (`mamba_v1`, `mamba_v2`):** Mô hình không gian trạng thái thuần túy trên chuỗi thời gian dài thiếu cơ chế phân tách dải tần trực giao như ngân hàng lọc ERB và tích chập 2D trên STFT, dẫn đến không tách được nhiễu chồng lấn lên *formant* (`SI-SDR` âm) và bị loại khỏi danh sách triển khai.

### 5.2. Phân tích hiện tượng Lệch băng thông $16\text{ kHz} \rightarrow 48\text{ kHz}$ (`protocol v3`, `hash: 311ca878f7ac604f`)

Khi thử nghiệm tinh chỉnh sâu hơn ở phiên bản **`dfn3_ft_vivos_v2`** (8 epoch với dữ liệu VIVOS + ViNeu và `P_REVERB = 0.3` trên tập kiểm thử VIVOS + DEMAND $48\text{ kHz}$), nhóm ghi nhận hiện tượng suy giảm khi đánh giá trên phổ toàn dải:

| Phiên bản mô hình | `SI-SDR` (dB) $\uparrow$ | `STOI` $\uparrow$ | `PESQ torch loss` $\downarrow$ | Nguyên nhân kỹ thuật | 
| ----- | ----- | ----- | ----- | ----- | 
| `dfn3` (Pretrained gốc) | **14.9887** | **0.9032** | **1.9848** | Bảo toàn năng lượng dải cao $> 8\text{ kHz}$. | 
| `dfn3_ft_vivos_v2` | 11.2364 | 0.8764 | 2.7381 | Suy giảm `-3.7523 dB` do **Bandwidth Mismatch**. | 

**Phân tích khoa học:** Dữ liệu VIVOS gốc được thu ở tần số lấy mẫu $16\text{ kHz}$ (băng thông hữu ích $\le 8\text{ kHz}$). Khi nội suy lên $48\text{ kHz}$ và tinh chỉnh quá sâu ở bản `v2`, dải tần từ $8\text{ kHz}$ đến $24\text{ kHz}$ của tín hiệu đích luôn bằng $0$, khiến mô hình học nhầm rằng mọi thành phần tần số cao đều là nhiễu và cắt cụt độ sáng tự nhiên của giọng nói. Đây là cơ sở thực nghiệm vững chắc để nhóm quyết định **chốt `dfn3_ft_vivos_v1`** làm mô hình sản phẩm chính thức.

### 5.3. Kết quả nhánh Chưng cất tri thức & Mô hình siêu nhẹ (`eval48` & `overnight_v2`)

Trên giao thức đánh giá `eval48` (20 cặp VIVOS test + DEMAND $48\text{ kHz}$, thống kê cả trên toàn bộ 20 cặp lẫn 18 cặp hợp lệ sau khi loại 2 cặp khoảng lặng đầu vào), các mô hình siêu nhẹ đạt hiệu quả nén ấn tượng:

| Mô hình | Số tham số | Mục tiêu huấn luyện | `SI-SDR` (20 / 18 cặp) $\uparrow$ | `STOI` (18 cặp) $\uparrow$ | `PESQ` (ITU) $\uparrow$ | `Best Eval SI-SDR` (`v2` + penalty) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `noisy` (Chưa lọc) | — | — | 16.49 / 18.32 dB | 0.9767 | 3.137 | — | 
| `dfn3_teacher` | \~2.3M | Pretrained (`48 kHz`) | 17.77 / 19.74 dB | 0.9731 | 3.368 | — | 
| **`gtcrn48_distilled`** | **196.8K** | Teacher (`48 kHz`) | **20.98 / 23.32 dB** | 0.9715 | 3.286 | **20.986 dB** | 
| **`dtln_clean`** | **1,016.2K** | Clean (`16 kHz`) | **19.44 / 21.60 dB** | 0.9708 | 3.373 | **22.190 dB** | 
| `gtcrn_distilled_w24` | 697.8K | Teacher (`16 kHz`) | 17.94 / 19.94 dB | 0.9717 | 3.256 | 20.466 dB | 
| `gtcrn_distilled` | 196.8K | Teacher (`16 kHz`) | 17.51 / 19.46 dB | 0.9696 | 3.282 | 21.946 dB | 
| `dtln_distilled` | 1,016.2K | Teacher (`16 kHz`) | 16.94 / 18.83 dB | 0.9718 | **3.531** | 19.561 dB | 

Kết quả khẳng định hai giá trị bổ trợ: **`dfn3_ft_vivos_v1`** đạt độ ổn định và độ rõ lời nói `STOI` cao nhất trên tệp thực tế đa dạng nên được tích hợp làm động cơ mặc định của ứng dụng, trong khi **`GTCRN48` (196.8K tham số — nhỏ hơn** $11.7\times$ **so với DFN3)** đạt tới `20.986 dB` trên miền chuẩn hóa, mở ra hướng triển khai cực nhẹ cho thiết bị nhúng.

### 5.4. Kiểm thử hiệu năng ứng dụng thực tế trên CPU và Kiểm thử tự động (`pytest`)

* **Hiệu năng đồng nhất trên tệp chuẩn `speech_plus_noise_48k_mono.wav` (`15.0s`, `1 chunk`, trích xuất từ `results/benchmark.csv`):**

| Động cơ (`engine_name`) | Thời gian xử lý (`s`) | `RTF` $\downarrow$ | `Peak RAM` (MB) $\downarrow$ | `RAM Delta` (MB) | Đạt chuẩn `RTF < 0.30` | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **`dfn3_ft_vivos_v1`** *(Lượt khởi động nạp PyTorch)* | 5.612 | 0.374 *(\~0.11 khi warm)* | **575.43** | 455.64 | Cold-start | 
| **`dtln_v2`** *(Chưng cất/tinh chỉnh 16 kHz)* | **1.066** | **0.071** | **612.33** | **93.14** | Đạt (`True`) | 
| **`gtcrn_distilled_v2`** *(Chưng cất 16 kHz, 196.8K)* | **1.339** | **0.089** | **747.59** | 267.02 | Đạt (`True`) | 
| **`gtcrn48_v2`** *(Chưng cất 48 kHz, 196.8K)* | 2.369 | 0.158 | 1,523.88 | 863.70 | Đạt (`True`) | 
| **`dfnet2`** *(DeepFilterNet2 gốc)* | 1.881 | 0.125 | 1,567.57 | 104.05 | Đạt (`True`) | 
| **`mock`** *(Bộ lọc thông dải Butterworth)* | 0.939 | 0.063 | 902.21 | 115.64 | Đạt (`True`) | 

* **Phân tích hiệu năng & độ ổn định tệp dài:**

  * Ba mô hình **`dfn3_ft_vivos_v1` (`575.43 MB`)**, **`dtln_v2` (`612.33 MB`)** và **`gtcrn_distilled_v2` (`747.59 MB`)** đều giữ đỉnh tiêu thụ RAM thấp hơn ngưỡng mục tiêu `1,228.8 MB` (`1.2 GB`), trong đó **`dtln_v2`** xử lý tệp $15\text{s}$ chỉ mất **`1.066s` (`RTF = 0.071` — nhanh gấp** $14.1\times$ **thời gian thực)**.

  * Với tệp dài $150\text{ giây}$ (`3 chunks` $\le 60\text{s}$ + ghép nối *Hanning Overlap-Add*), **`dfn3_ft_vivos_v1`** hoàn thành toàn trình trong **`20.805s` (`RTF = 0.139`)** với đỉnh bộ nhớ ổn định ở `2,093.89 MB`, không xảy ra tràn RAM hay tiếng lách cách tại biên nối.

  * Mô hình bổ sung **`dpdfnet2_48khz_hr`** (`models/dpdfnet_engine.py`) vận hành hoàn toàn trên ONNX Runtime CPU ($10\text{ MB}$ trọng số, không cần PyTorch khi suy luận), sẵn sàng cho cả chế độ xử lý tệp và luồng trực tiếp WebRTC.

* **Kiểm thử tự động (`pytest`):** Đạt **`18/18` ca kiểm thử thành công (`18 passed`)**, bao phủ đầy đủ kiểm tra hợp lệ tệp rỗng/lỗi (`AudioValidationError`), chuyển đổi Stereo $\rightarrow$ Mono, nội suy đa pha $48\text{ kHz}$, ghép nối *Overlap-Add* không lệch độ dài mẫu, và suy luận luồng Real-time.

## 6. Phân công thực hiện, hạn chế và hướng phát triển

### 6.1. Đóng góp thực tế của các thành viên Nhóm 13

| Thành viên | Vai trò | Sản phẩm & Đóng góp cụ thể | 
| ----- | ----- | ----- | 
| **Bùi Phạm Hải Anh** | Nhóm trưởng – Kiến trúc & Tích hợp | Thiết kế kiến trúc 3 tầng `VDenoise1.1/`, hiện thực thuật toán phân đoạn $\le 60\text{s}$ & ghép nối Hanning *Overlap-Add* (`pipeline.py`, `audio_io.py`), xây dựng bộ đo telemetry `benchmark.py`, tích hợp đa động cơ (`dfn3_vivos`, `dpdfnet2_48khz_hr`) và tổng hợp báo cáo. | 
| **Hoàng Xuân Diệu** | Kỹ sư Mô hình AI | Thiết kế khung thực nghiệm `ml/`, tinh chỉnh thành công `dfn3_ft_vivos_v1`, phân tích hiện tượng *Bandwidth Mismatch* ở `v2`, xây dựng pipeline chưng cất tri thức (`GTCRN`, `DTLN`) và sửa lỗi suy biến hàm mất mát bằng `energy_penalty`. | 
| **Ngô Minh Đạt** | Kỹ sư Phát triển Ứng dụng | Xây dựng giao diện DAW Web Gradio (`app.py`, `theme.py`) và truyền tải WebRTC Streaming (`webrtc_stream.py`) cho hai chế độ Offline & Real-time, hiện thực giải mã đa định dạng `FFmpeg`, chuyển đổi Mono và vẽ phổ `Spectrogram`. | 
| **Đặng Huy Tú** | Kỹ sư Dữ liệu & Kiểm thử | Chuẩn hóa và kiểm định dữ liệu VIVOS, DEMAND, UrbanSound8K, ESC-50 (`AUDIT_2.md`, `build_eval_set.py`), xây dựng và vận hành thành công 18 ca kiểm thử tự động `pytest` cùng tài liệu hướng dẫn. | 

### 6.2. Hạn chế và hướng phát triển tiếp theo

* **Hạn chế:** (1) Tập dữ liệu tiếng Việt VIVOS có tần số lấy mẫu gốc $16\text{ kHz}$ nên hạn chế khả năng học đặc trưng dải tần siêu cao ($8\text{–}24\text{ kHz}$) nếu tinh chỉnh quá nhiều epoch; (2) Môi trường thực thi PyTorch + DeepFilterNet chiếm khoảng $0.58\text{–}2.09\text{ GB}$ RAM tùy độ dài tệp và trạng thái nạp thư viện; (3) Chưa tích hợp tự động bộ chấm điểm cảm nhận không tham chiếu `DNSMOS P.835` ngay trong giao diện người dùng.

* **Hướng phát triển:** (1) Xuất bản mô hình siêu nhẹ **`GTCRN48` (196.8K tham số)** sang **ONNX Runtime (INT8/FP16)** tương tự mô hình `DPDFNet2` để giảm RAM xuống dưới $300\text{ MB}$; (2) Kết hợp mạng **Mở rộng băng thông (Bandwidth Extension – BWE)** và bổ sung ngữ liệu thu âm tiếng Việt $48\text{ kHz}$ tự nhiên; (3) Đóng gói ứng dụng thành tệp thực thi độc lập một chạm trên Windows/macOS.