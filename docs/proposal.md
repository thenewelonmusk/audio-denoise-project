# SẢN PHẨM 1 – BÁO CÁO PHÂN TÍCH SỰ CẦN THIẾT CỦA HỆ THỐNG

**TRƯỜNG ĐẠI HỌC CÔNG NGHỆ – ĐẠI HỌC QUỐC GIA HÀ NỘI**  
**Học phần:** Trí tuệ nhân tạo (`UET.CS2046_6`) – **Nhóm 13**  
**Tên đề tài:** Hệ thống Khử nhiễu Giọng nói bằng Mô hình AI Nhỏ (*AI Speech Enhancement & Denoising – VDenoise*)  

**Danh sách thành viên thực hiện:**
* **Bùi Phạm Hải Anh** (Thành viên A – Nhóm trưởng): Thiết kế kiến trúc hệ thống, điều phối tích hợp, giải thuật phân đoạn âm thanh (*chunking & overlap-add*) và đo kiểm hiệu năng.
* **Hoàng Xuân Diệu** (Thành viên B): Nghiên cứu, huấn luyện/tinh chỉnh (*fine-tune*) mô hình AI khử nhiễu và chưng cất tri thức (*knowledge distillation*).
* **Ngô Minh Đạt** (Thành viên C): Phát triển giao diện ứng dụng người dùng, xử lý giải mã đa định dạng âm thanh và trực quan hóa phổ tín hiệu.
* **Đặng Huy Tú** (Thành viên D): Xây dựng bộ dữ liệu tiếng Việt và tạp âm môi trường, thiết kế kịch bản kiểm thử tự động và tổng hợp tài liệu.

---

## 1. Bối cảnh và vấn đề thực tiễn

Trong bối cảnh học tập trực tuyến, làm việc từ xa và sản xuất nội dung số (bài giảng điện tử, podcast, phỏng vấn hiện trường, ghi âm cuộc họp) ngày càng phổ biến, đa số người dùng sử dụng microphone tích hợp sẵn trên máy tính xách tay, tai nghe phổ thông hoặc thu âm trực tiếp trong môi trường sinh hoạt không cách âm. Các bản ghi âm thực tế này thường xuyên suy giảm chất lượng nghiêm trọng bởi hai nhóm tác nhân chính:

* **Nhiễu nền dừng (Stationary Background Noise):** Tiếng quạt tản nhiệt máy tính, điều hòa không khí, tiếng ù điện tử hoặc tiếng động cơ nền làm giảm tỷ lệ tín hiệu trên nhiễu (SNR), gây khó nghe và mệt mỏi thính giác khi theo dõi thời gian dài.
* **Nhiễu biến thiên không dừng và tạp âm sinh hoạt phức tạp (Non-Stationary Noise):** Tiếng gõ bàn phím, nhấp chuột, tiếng còi xe ngoài đường, tiếng mưa gió, tiếng trẻ em hoặc tiếng dội phòng xuất hiện đột ngột. Các dạng nhiễu này chồng lấn trực tiếp lên dải tần số cơ bản và cấu trúc *formant* của giọng nói, đặc biệt dễ làm biến dạng hệ thống 6 thanh điệu và các phụ âm xát đặc thù của tiếng Việt.

## 2. Đối tượng người dùng và nhu cầu sử dụng

Hệ thống hướng tới 4 nhóm người dùng cá nhân phổ thông sử dụng máy tính cá nhân (laptop chạy CPU Intel Core i3/i5/i7 hoặc AMD Ryzen, không bắt buộc có GPU rời):

* **Sinh viên và giảng viên:** Làm sạch âm thanh bài giảng ghi hình tại nhà, thuyết trình nhóm, bài tập vấn đáp hoặc ghi âm buổi học trên giảng đường có nhiều tiếng ồn xung quanh.
* **Nhân viên văn phòng và người làm việc từ xa:** Cải thiện chất lượng bản ghi âm cuộc họp trực tuyến, phỏng vấn khách hàng hoặc ghi chú giọng nói trong không gian làm việc mở.
* **Nhà sáng tạo nội dung độc lập (Podcaster, YouTuber, biên tập viên):** Xử lý hậu kỳ nhanh các tệp thu âm hiện trường ở nhiều định dạng khác nhau (MP3, M4A, WAV, FLAC) mà không cần phần mềm phòng thu chuyên dụng đắt tiền.
* **Người dùng cần tính năng khử nhiễu trực tiếp (Real-time Streaming):** Lọc tạp âm nền tức thời từ microphone phục vụ giao tiếp hoặc thu âm trực tiếp trên máy cục bộ.

## 3. Khảo sát các giải pháp hiện có

Trước khi xây dựng hệ thống, nhóm tiến hành khảo sát 3 nhóm giải pháp khử nhiễu hiện hành và chỉ ra các khoảng trống kỹ thuật cần giải quyết:

| Nhóm giải pháp | Đại diện tiêu biểu | Ưu điểm | Hạn chế trong bối cảnh người dùng cá nhân |
| :--- | :--- | :--- | :--- |
| **Xử lý tín hiệu số cổ điển (Classical DSP)** | Spectral Subtraction, Wiener Filter, bộ lọc giảm ồn cơ bản trong Audacity | Tốc độ rất nhanh, tiêu thụ tài nguyên thấp | Chỉ hiệu quả với nhiễu dừng; khi gặp nhiễu biến thiên thường để lại tiếng méo kim loại (*musical noise*) và không khôi phục được độ tự nhiên của giọng nói. |
| **Mô hình AI mã nguồn mở nguyên bản (Pretrained Out-of-Domain)** | RNNoise, DeepFilterNet2/3 bản gốc chưa tinh chỉnh | Khả năng tổng quát khá tốt trên dữ liệu chuẩn quốc tế (tiếng Anh) | Chưa thích nghi với âm sắc 6 thanh điệu tiếng Việt và các tạp âm sinh hoạt đặc thù tại Việt Nam, đôi khi cắt cụt âm cuối hoặc để sót tạp âm nền. |
| **Dịch vụ khử nhiễu đám mây & Mô hình tạo sinh cỡ lớn** | Adobe Podcast Enhance, Krisp, các mô hình Diffusion / Audio-LLM (> 100M tham số) | Chất lượng phục hồi giọng nói cao | Phụ thuộc kết nối Internet, phát sinh chi phí thuê bao, đòi hỏi GPU mạnh nếu tự triển khai và tiềm ẩn rủi ro lộ lọt dữ liệu hội thoại riêng tư lên máy chủ bên thứ ba. |

## 4. Lý do cần xây dựng hệ thống

Từ kết quả khảo sát trên, việc xây dựng một ứng dụng khử nhiễu giọng nói chạy hoàn toàn cục bộ (*offline-first* & *local streaming*) là cần thiết vì 4 lý do cốt lõi:

* **Bảo mật tuyệt đối dữ liệu giọng nói:** Toàn bộ quá trình giải mã, phân đoạn và suy luận AI diễn ra trực tiếp trên thiết bị cá nhân, không gửi tệp âm thanh ra ngoài mạng Internet.
* **Tối ưu hóa cho tiếng Việt và tạp âm đời sống:** Tinh chỉnh mô hình học sâu trên ngữ liệu tiếng Việt (VIVOS) kết hợp tạp âm môi trường thực tế (DEMAND, ESC-50) giúp bảo toàn thanh điệu và độ rõ ngữ âm tốt hơn mô hình gốc.
* **Xử lý được tệp âm thanh dài bất kỳ trên máy cấu hình phổ thông:** Áp dụng cơ chế phân đoạn âm thanh (*chunking*) tối đa 60 giây kết hợp ghép nối mượt mà (*overlap-add*) giúp loại bỏ nguy cơ tràn bộ nhớ RAM khi người dùng đưa vào các bản ghi dài hàng chục phút.
* **Hỗ trợ đa định dạng đầu vào liền mạch:** Tự động chuyển đổi các định dạng phổ biến từ điện thoại và máy tính (MP3, M4A, AAC, FLAC, OGG, WAV) sang chuẩn xử lý nội bộ và trực quan hóa kết quả bằng biểu đồ phổ *Spectrogram*.

## 5. Vai trò và lợi ích của việc tích hợp AI

Trí tuệ nhân tạo đóng vai trò hạt nhân quyết định chất lượng khử nhiễu của toàn bộ hệ thống:

* **Học biểu diễn phi tuyến trên miền Thời gian – Tần số (Time-Frequency):** Thay vì cắt ngưỡng biên độ tuyến tính như bộ lọc DSP cổ điển, mạng nơ-ron sâu khai thác dải lọc ERB (*Equivalent Rectangular Bandwidth*) mô phỏng thính giác người kết hợp lọc sâu phức (*Complex Deep Filtering*) để tách biệt chính xác thành phần giọng nói và tạp âm ngay cả khi chúng chồng lấn tần số.
* **Thích nghi miền dữ liệu qua Tinh chỉnh (*Fine-tuning*):** Tận dụng tri thức tiền huấn luyện từ mô hình nền tảng quy mô nhỏ ($\le 20\text{M}$ tham số) và tinh chỉnh có kiểm soát giúp mô hình nhận diện đúng đặc trưng thanh điệu tiếng Việt với chi phí huấn luyện thấp.
* **Cân bằng giữa chất lượng âm học và tốc độ thực thi CPU:** Nhờ kiến trúc gọn nhẹ (~2.3M tham số), mô hình AI suy luận nhanh gấp nhiều lần thời gian thực ngay trên CPU laptop thông thường mà vẫn nâng cao rõ rệt các chỉ số chất lượng âm thanh chuẩn quốc tế (SI-SDR, STOI, PESQ).

## 6. Mục tiêu, phạm vi và kết quả kỳ vọng

### Mục tiêu kỹ thuật
* **Quy mô mô hình:** Sử dụng mô hình AI nhỏ gọn $\le 20\text{M}$ tham số (thực tế đạt ~2.3M tham số), dung lượng đóng gói gọn nhẹ, vận hành độc lập trên CPU.
* **Hiệu năng vận hành:** Hệ số thời gian thực $\text{RTF} < 0.30$ trên CPU laptop phổ thông; xử lý ổn định tệp dài $> 60\text{s}$ thông qua phân đoạn khối tối đa 1 phút và ghép nối *overlap-add* không gây tiếng lách cách tại biên nối.
* **Chất lượng âm thanh:** Cải thiện đồng thời chỉ số tách nguồn `SI-SDR` (dB), độ rõ lời nói `STOI` ($\ge 0.90$) và chỉ số cảm nhận chất lượng `PESQ` so với tín hiệu gốc chưa xử lý.

### Phạm vi triển khai
* **Trong phạm vi (In-Scope):** Ứng dụng Web cục bộ xây dựng bằng Gradio (`VDenoise1.1/`) hỗ trợ 2 chế độ (xử lý tệp tải lên đa định dạng & khử nhiễu trực tiếp từ microphone); đường ống tiền xử lý – phân đoạn – suy luận AI – ghép nối; bộ công cụ huấn luyện, chưng cất và đánh giá thực nghiệm độc lập (`ml/`); bộ kiểm thử tự động `pytest`.
* **Ngoài phạm vi (Out-of-Scope):** Không xây dựng hệ thống máy chủ đám mây phân tán, cơ sở dữ liệu người dùng hoặc huấn luyện từ đầu các mô hình tạo sinh hàng trăm triệu tham số.

### Kết quả kỳ vọng (Sản phẩm bàn giao)
1. **Sản phẩm 1 (`docs/proposal.md`):** Báo cáo phân tích sự cần thiết và đề xuất kỹ thuật của hệ thống.
2. **Sản phẩm 2 (`docs/final_report.md`):** Báo cáo sản phẩm hoàn chỉnh kèm kiến trúc, phương pháp AI, bảng đối chứng thực nghiệm và đánh giá kiểm thử.
3. **Sản phẩm phần mềm & trọng số mô hình (`VDenoise1.1/` & `ml/`):** Mã nguồn hoàn chỉnh, trọng số mô hình đã tinh chỉnh (`dfn3_ft_vivos_v1`), bộ kiểm thử tự động đạt $100\%$ ca kiểm thử và ứng dụng demo chạy trực tiếp.
4. **Sản phẩm 3 (`docs/ai_usage_log.md`):** Nhật ký sử dụng AI minh bạch của cả 4 thành viên trong suốt quá trình thực hiện đề tài.