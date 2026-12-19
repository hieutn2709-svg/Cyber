# CaliSTIX · Phiếu AI và kiểm tra độ nhạy của kết quả pilot

Ngày 16/12/2026 · **G3 chưa duyệt · E0 chưa chạy · Không thay nhãn gốc**. [Phần bài báo](../../../paper/context_coverage_results.md) · [Số liệu](results.json) · [Bảng chấm lại](scores.csv) · [Quy tắc](rules.json).

## Cách đọc phiếu

Ba tác nhân AI cùng họ mô hình nhận cùng một danh sách 21 lớp và vị trí cần xét trong ngữ cảnh tối đa 132 ký tự về mỗi phía, không kèm nhãn nguồn hoặc dự đoán. Có 1.269 lần đọc trên 423 dòng, tương ứng 418 vị trí khác nhau: bốn vị trí dùng chung ở hai phiếu và một vị trí lỗi trên hai bộ tách. Các dòng lặp cho cùng quyết định. Tác nhân C đọc lại 67 dòng chưa nhất trí, lần này được xem hai phiếu kia. Không tính lại C như người đọc mới. Chỉ giữ một loại nếu cả ba nhất trí ở mức tự đánh giá từ trung bình trở lên, hoặc có hai phiếu như vậy và C xác nhận khi đọc lại. Các quy tắc được xây dựng sau pilot để thăm dò, không phải đăng ký trước. Đồng thuận AI không chứng minh nhãn đúng.

| Phiếu | Dòng | Nhất trí ba phiếu đủ mức | Bổ sung sau đọc lại | Chưa xác định |
|---|---:|---:|---:|---:|
| L · Trùng biên nhưng khác loại | 287 | 250 | 17 | 20 |
| R · Mẫu G2 | 120 | 90 | 10 | 20 |
| H · Các lỗi cũ | 16 | 16 | 0 | 0 |
| Tổng | 423 | 356 | 27 | 40 |

383 dòng có đề xuất, tương ứng 378 vị trí khác nhau. Nhãn đề xuất cho H mô tả ý nghĩa đoạn được chọn, không xác nhận việc sửa biên. 120/120 trường hợp mẫu từng khôi phục đúng mã BIO chỉ cho thấy khả năng mã hoá và giải mã nhãn gốc. Trong 100 trường hợp R có đề xuất ngữ nghĩa, 66 trùng nhãn gốc và 34 khác. Chưa có cơ sở thay nhãn.

Hai tác nhân D/E đọc lại 40 dòng chưa chốt, dùng ngữ cảnh tối đa 600 ký tự mỗi phía và không xem phiếu trước. Cả hai cùng để ngỏ loại thực thể. Họ thống nhất 25 trường hợp nằm ngoài phạm vi hoặc không phải một thực thể riêng, 9 trường hợp cần xét lại biên, 2 trường hợp đa nghĩa. Còn 4 khác nhau về lý do (L025, L086, R050, R103). Ví dụ R099 dùng IP theo nghĩa sở hữu trí tuệ. Không tự chuyển các dòng bỏ ngỏ thành nhãn âm. Các phiếu chi tiết cùng ngữ cảnh nằm ở gói riêng trên Drive.

## Chấm cùng dự đoán bằng các quy ước tham chiếu khác nhau

Không thay trọng số, không suy luận thêm, chỉ thay loại thực thể trong bộ nhớ tại 287 vị trí thuộc 18 dòng dev. Chỉ phiếu L tham gia. Trong 267 đề xuất, 99 trùng dev, 99 trùng train, 69 khác cả hai. Giữ nguyên 20 ca chưa rõ. Như vậy, phương án sau rà soát thay 168 nhãn trong 5.359 thực thể. Điểm cửa sổ trượt chuyển từ 55,48 lên 56,10; đây là thay đổi trong cách chấm. Kết quả báo cáo chính vẫn là 40,78 và 55,48. Hàng boundary_only trong bảng chỉ đo khớp vị trí. Không đối chiếu hàng này với chỉ số yêu cầu cả vị trí lẫn loại.

Khi cố định vị trí và số lượng thực thể, Micro-F1 = 200 × TP / (số nhãn chuẩn + số dự đoán). Hai mẫu số tương ứng là 8.518 và 10.967. Mỗi vị trí chỉ nhận một nhãn chung cho hai phương án. Tối thiểu và tối đa từng đóng góp rồi cộng phần cố định, không dùng hai bộ nhãn khác nhau để so sánh. Bốn đầu mút được chấm lại bằng bộ chấm cũ.

| Tập loại có thể chọn tại mỗi vị trí | TP đoạn đầu / cửa sổ tại cực tiểu | TP tại cực đại | Khoảng chênh lệch, điểm % |
|---|---:|---:|---:|
| Một trong hai nhãn nguồn | 1.740 / 2.978 | 1.726 / 3.084 | +13,45 đến +15,72 |
| Bất kỳ trong 21 nhãn | 1.744 / 2.982 | 1.726 / 3.100 | +13,43 đến +16,01 |

Đây là cận theo các phương án gán loại, không phải khoảng tin cậy thống kê. Phân tích không xử lý nhãn thiếu, thay đổi biên, chọn lại mô hình hay việc văn bản lặp giữa train và dev.

## Kiểm tra kỹ thuật và tập ngoài

- [13 lỗi BERT](controls/bert_changes.csv) đều liên quan ký tự điều khiển U+0008 hoặc ký tự nối U+200D. Sáu vị trí khác thay đổi ngoài nhãn. Ba lỗi dev trùng nguyên dòng train tương ứng; ba trường hợp train cũng lặp trong train. Trên [64 văn bản dựng có đối chứng](controls/controls.json), gồm 32 văn bản nhiều cửa sổ, mở rộng biên đạt 64/64 nếu ký tự ẩn nằm trong nhãn, 0/64 nếu nằm ngoài. BERT gốc cho kết quả ngược lại. Không áp dụng quy tắc mới chung cho mọi nguồn. Cần quy ước riêng theo cách chú thích của từng nguồn.
- [34 báo cáo](controls/external_controls.csv) không có hai ký tự cần xét nên không kiểm định được quy tắc BERT. SecureBERT gặp 3.310 vị trí token toàn khoảng trắng, 4.265 lượt nếu tính cả phần lặp của các cửa sổ. Đây là lượng vị trí chịu tác động của chính sách che token, không phải số dự đoán sai. Chưa duyệt mặt nạ huấn luyện.
- Hai tác nhân đọc văn bản và so sánh nguồn, cùng đề nghị ghép A02/A12, A08/A34 và A13/A14. Hai cặp đầu không trùng chuỗi 10 đơn vị sau chuẩn hoá. Để tránh tách những bài có thể cùng nguồn sự kiện, gộp các liên kết do ít nhất một tác nhân đề xuất: 28 nhóm dự kiến, gồm 23 bài đứng riêng, 2 cặp cùng nhận định và 3 nhóm còn tranh luận (7 bài). Đây không phải 28 quan sát độc lập đã xác minh. Không mở nhãn kiểm thử. [Nguồn văn bản và phiên bản](../external_inputs.json).
- G3 vẫn chờ giao thức, tám nhãn trọng yếu và các xác nhận theo [phiếu quyết định](../protocol_review.md). Chưa lập chữ ký, sửa dữ liệu hay kích hoạt huấn luyện.

## Tái lập

Dùng gói riêng ngày 16/12 đã kiểm SHA, giải nén gói Replay để có kit/, archive/, outside/ và gói phiếu AI để có review/, votes/. Từ thư mục gốc kho mã, đặt các đường dẫn dưới đây trỏ tới các thư mục tương ứng. Python 3.12, tokenizers 0.22.1, NumPy. Dùng thư mục đầu ra mới, nằm ngoài Git. Không cần GPU. Chương trình tính lại kết quả từ các phiếu đã lưu; không giả định sinh lại văn bản AI sẽ cho cùng phiếu.

```bash
python -B calistix/scripts/ai_review.py --kit kit --archive archive --forms review --votes votes --out replay_ai
python -B calistix/scripts/boundary_controls.py --kit kit --archive archive --outside outside --out controls_ai
```

Đối chiếu replay_ai/summary/ với results.json, scores.csv và controls_ai/ với controls/. Chỉ chia sẻ kết quả tổng hợp. Giữ riêng các phiếu chứa ngữ cảnh, nhận xét tự do và bảng kiểm tra theo từng vị trí.
