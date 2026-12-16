# Phiếu rà soát trước khi chạy E0 — CaliSTIX

**Cập nhật 16/12/2026 · Chưa được duyệt (NO_GO) · 0/9 lượt E0 được xác minh.**

Phiếu này tổng hợp bằng chứng để nhóm xem xét. Phiếu không thay thế `TEAM_PROTOCOL_LOCK_v1.1`, chữ ký cá nhân hay tệp `results/gate_approval.json`. Nhóm có thể xét duyệt G3 mà chưa cần kết quả E0.

## 1. Phạm vi đã kiểm tra

| Nội dung | Bằng chứng | Phần còn thiếu |
|---|---|---|
| Pilot 256 | [Kết quả đã đối chiếu](window_audit.json): 3.526 bước, seed 1; tái lập 1.385/1.385 dòng. | Không tính vào chín lượt chính thức ở 512 token. |
| G0 — môi trường | Tesla T4 chạy được pilot RoBERTa. | Cần biên bản CUDA FP32 PASS của từng mô hình trên đúng phiên bản mã dự kiến dùng. |
| G1 — độ bao phủ | [20 dòng dài](long_rows.csv) cho thấy ảnh hưởng của giới hạn độ dài. | Cần bảng bao phủ đủ 5.359 thực thể cho từng bộ tách token ở 256 và 512; SecureBERT 1.024 báo riêng theo giao thức. |
| G2 — biểu diễn nhãn | Kiểm tra 34.271 thực thể cho từng bộ tách token ở 512/128. RoBERTa và SecureBERT khôi phục đầy đủ; BERT gốc lỗi 13. [Quy tắc thử](bert_shadow.json) khôi phục cả 13, chưa được nghiệm thu. | Người rà soát đối chiếu cùng mẫu phân tầng ít nhất 120 trường hợp mỗi mô hình, kiểm 13 biên BERT và các sự kiện chồng vị trí trên đúng mã nguồn. Không đồng nhất 8 sự kiện cũ, 52 sự kiện trong lần thử trước và 6+2 sự kiện hiện tại chỉ dựa trên số lượng. |
| Tính độc lập | [Kiểm tra trùng](overlap.json): 767 dòng huấn luyện xuất hiện trong 30 dòng dev dài hơn ở ngưỡng 80 ký tự. | Cần mã báo cáo gốc hoặc nguồn độc lập. Không tái đặt tên phần dev còn lại thành tập kiểm thử. |

## 2. Nội dung đưa ra xét duyệt

- **Giao thức tham chiếu:** [T2-N2-2026-11-10-v1.1](../../vendor/p3/configs/transformer_protocol.json), đang là bản dự thảo. Giữ nguyên 14.103 dòng train, 1.385 dòng dev, 21 nhãn và bộ chấm khớp chính xác. Đối chiếu SHA-256 cho dữ liệu, bộ chấm và phiên bản mã trước khi ký.
- **Thiết kế:** RoBERTa, BERT và SecureBERT; mỗi mô hình thực hiện ba seed 1, 42, 2026 với Softmax, FP32, cửa sổ 512 token chồng 128, batch 8, learning rate 0,00002, weight decay 0,01, tối đa 8 epoch, dừng sau 3 epoch không cải thiện. Chọn checkpoint theo Micro-F1 dev. Cần thống nhất rõ cách ghép dự đoán và cách xử lý vùng biên trước khi chạy.
- **So sánh:** dùng kết quả spaCy cùng ba seed. Báo cáo trung bình, độ lệch chuẩn, điểm từng seed và từng nhãn. Theo [tiêu chí chọn mô hình](../../vendor/unified/docs/MODEL_SELECTION_GATE.md), mức tăng Micro-F1 trung bình tối thiểu là 1 điểm phần trăm; Macro-F1 được giảm tối đa 1 điểm, mỗi nhãn trọng yếu tối đa 5 điểm. Đây là tiêu chí sàng lọc sau thí nghiệm, chưa phải kết quả.
- **Tám nhãn trọng yếu:** cần bản danh sách có nguồn, ngày và người chốt. Không suy ra danh sách từ điểm dev đã xem. Nếu chưa từng chốt, cần ghi nhận nhóm đã xem kết quả pilot, nêu căn cứ nghiệp vụ rồi đăng ký cho đợt mới trước khi xem bất kỳ điểm E0 nào.

## 3. Trách nhiệm và quyết định

| Vai trò | Nội dung phải đối chiếu | Trạng thái |
|---|---|---|
| Người 1 — trưởng nhóm | Phiên bản giao thức, 8 nhãn, tiêu chí C1–C5, phương án dữ liệu độc lập và danh mục bằng chứng. | Chưa có xác nhận trong hồ sơ đã kiểm tra. |
| Người 2 — phụ trách mô hình | Phiên bản mã và tokenizer, cấu hình, hàm băm, log G0–G2, thay đổi so với mã nguồn, lệnh tái lập; tách mã thử khỏi bản chính. | Đã có số liệu thăm dò; thiếu nghiệm thu đúng bản phát hành. |
| Người 3 — kiểm tra độc lập | Kiểm thủ công mẫu G2, truy vết lỗi, so sánh trước/sau sửa và ghi nhận chấp nhận hoặc yêu cầu sửa. | [Hồ sơ trước đây](../../vendor/unified/docs/G2R_GATE_AND_RISKS.md) còn yêu cầu sửa. Chưa có xác nhận thay thế. |

Mỗi người ghi rõ họ tên, vai trò, ngày, quyết định và SHA-256 của gói được xem xét trong hồ sơ ký. Hồ sơ nguồn `GATE_STATUS.csv` ngày 17/11/2026 yêu cầu ba phê duyệt thực tế, trong khi JSON giao thức chỉ nêu hai vai trò tại G3. Trưởng nhóm cần giải quyết điểm này bằng văn bản. Tạm áp dụng yêu cầu ba xác nhận trong hồ sơ nguồn; không tạo chữ ký hoặc tự gán quyết định.

## 4. Chuẩn bị đánh giá độc lập

1. Lập bảng ánh xạ mỗi dòng về báo cáo gốc. Gom các bản sao, bản dịch và đoạn trích cùng báo cáo trước khi chia tập. Nếu không thể truy nguyên, thu thập một tập báo cáo khác có nguồn và thời điểm xác định.
2. Ghi nhận nguồn, thời gian, điều kiện sử dụng và quy tắc lấy mẫu. Kiểm tra trùng văn bản và duyệt thủ công các trường hợp gần trùng với train/dev. Chốt danh mục, hướng dẫn gán nhãn và cách xử lý bất đồng trước khi chấm.
3. Đóng băng báo cáo và nhãn kiểm thử bằng SHA-256 trước khi chọn mô hình tích hợp. Tách dữ liệu hiệu chỉnh ngưỡng khỏi tập kiểm thử. Chỉ mở điểm kiểm thử sau khi đã khóa mô hình và quy tắc suy luận.

**Kết luận hiện thời:** dùng kết quả 13/12 để viết phần phương pháp và phân tích sai số của pilot. Không suy rộng sang báo cáo chưa thấy, không dùng kết quả này để tuyên bố đã hoàn tất E0, hiệu chỉnh độ tin cậy hoặc trích xuất quan hệ.
