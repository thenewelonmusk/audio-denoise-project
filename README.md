# Hệ thống Khử nhiễu Giọng nói & Âm thanh AI (Acoustic Studio)

**Môn học:** Trí tuệ Nhân tạo (`UET.CS2046` — Nhóm 13)  
**Giao diện:** Gradio DAW + WebRTC Real-time Audio

---

## 1. Tính năng chính

* **Xử lý Tệp đa định dạng:** Hỗ trợ `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg` (tự động giải mã qua `ffmpeg` và chuẩn hóa về $48\text{ kHz}$ Mono `float32`).
* **Xử lý tệp dài không giới hạn:** Tự động chia nhỏ tệp $> 60\text{s}$ và tái cấu trúc bằng thuật toán **Overlap-Add (OLA)** cửa sổ Hanning $0.5\text{s}$ để tránh méo/lách cách tại điểm nối.
* **Khử nhiễu trực tiếp (Live Streaming):** Thu âm từ Microphone qua **WebRTC** (kèm chế độ dự phòng HTTP Chunk), hỗ trợ chuyển đổi nóng mô hình AI, **A/B Bypass (Gốc / AI)**, **Dry/Wet Mix (%)**, **Attenuation Limit (dB)** và đo mức VU/độ trễ theo thời gian thực.
* **Phân tích & Đo hiệu năng:** Đối chiếu âm thanh Before/After, hiển thị biểu đồ phổ tần số STFT Spectrogram, hệ số thời gian thực (`RTF`) và mức tiêu thụ RAM (`Peak RAM`).
* **Đa mô hình Plug-and-Play (`VDenoise1.1/models/`):** Tự động quét và đồng bộ danh sách mô hình khi khởi động:
  * `dfnet2` *(Mặc định)*: DeepFilterNet2 Pretrained $48\text{ kHz}$
  * `dfn3` / `dfn3_ft_vivos_v1`: DeepFilterNet3 gốc và bản fine-tune trên dữ liệu tiếng Việt **VIVOS**
  * `dpdfnet2` / `dpdfnet4` / `dpdfnet8` *(và các biến thể `48khz_hr`, `8khz`)*: DPDFNet ONNX
  * `dtln_v2`, `gtcrn48_v2`, `gtcrn_distilled_v2`: Các mô hình khử nhiễu gọn nhẹ / chưng cất tri thức
  * `mock`: Bộ lọc dải thông Butterworth ($100\text{ Hz} - 7.5\text{ kHz}$) chạy thuần CPU để kiểm thử đường ống

---

## 2. Cấu trúc thư mục

```text
thenewelonmusk-audio-denoise-project/
├── README.md
├── data/
│   └── samples/
│       └── sample_phone_record.m4a        # Mẫu âm thanh kiểm thử
├── docs/
│   ├── proposal.md                        # Đề cương đồ án
│   └── final_report.md                    # Báo cáo tổng kết cuối kỳ
├── ml/                                    # Huấn luyện, fine-tune & đánh giá ngoại tuyến
│   ├── adapters/                          # Adapter đánh giá các kiến trúc mô hình
│   ├── eval/                              # Bộ đo lường định lượng & manifests đánh giá
│   ├── final_models/                      # Checkpoint các mô hình sau huấn luyện
│   ├── kaggle/                            # Script chạy huấn luyện & benchmark trên Kaggle
│   ├── models/                            # Trọng số mô hình đã đóng gói (dfn3, dtln_v2, gtcrn48_v2, gtcrn_distilled_v2)
│   ├── notebooks/                         # Notebook fine-tune & tái lập thực nghiệm
│   └── reports/                           # Kết quả benchmark định lượng
└── VDenoise1.1/                           # Ứng dụng chính (Acoustic Studio DAW)
    ├── run.bat                            # Script tự động tạo .venv, cài thư viện & chạy app (Windows)
    ├── app.py                             # Giao diện Web DAW (Gradio + WebRTC)
    ├── requirements.txt                   # Thư viện phụ thuộc của ứng dụng
    ├── compat/deepfilterlib_shim/         # Shim tương thích deepfilterlib
    ├── ml/models/dpdfnet/                 # Trọng số ONNX của họ mô hình DPDFNet
    ├── models/                            # Các engine suy luận & models_registry.json
    ├── src/                               # Lõi xử lý tín hiệu (audio_io, pipeline, engine_interface, webrtc_stream, theme)
    └── tests/                             # Bộ kiểm thử tự động (pytest)
```

---

## 3. Cài đặt & Khởi chạy

### Yêu cầu hệ thống
* **Python 3.10 hoặc 3.11** (bắt buộc dùng `numpy<2.0` để tương thích `deepfilternet` / `deepfilterlib`; không dùng Python 3.12+).
* Trọng số mô hình fine-tune đặt tại `ml/final_models/dfn3_ft_vivos_v1/` (gồm `config.ini` và `checkpoints/model_7.ckpt.best`).

### Cách 1: Chạy tự động trên Windows (Khuyên dùng)
1. Mở thư mục `VDenoise1.1/` và chạy **`run.bat`** (script tự động tạo `.venv`, cài đặt thư viện và khởi động server).
2. Mở trình duyệt tại **`http://127.0.0.1:7860`**.

### Cách 2: Cài đặt thủ công (Linux / macOS)
```bash
cd VDenoise1.1
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "numpy<2.0" "packaging<24.0"
pip install -r requirements.txt
pip install deepfilterlib==0.5.6
pip install --no-deps deepfilternet==0.5.6
python app.py
```

---

## 4. Kiểm thử & Benchmark CLI

Chạy tại thư mục `VDenoise1.1/` sau khi đã kích hoạt môi trường ảo `.venv`:

* **Chạy toàn bộ unit test & QA (`pytest`):**
  ```bash
  python -m pytest tests -v
  ```
* **Chạy benchmark hiệu năng qua CLI:**
  ```bash
  python -c "from src.pipeline import run_pipeline; res = run_pipeline('../data/samples/sample_phone_record.m4a', engine_name='dfn3_ft_vivos_v1', log_benchmark=True); print('Chunks:', res['num_chunks'], '| RTF:', res['rtf'], '| Peak RAM (MB):', res['peak_ram_mb'])"
  ```