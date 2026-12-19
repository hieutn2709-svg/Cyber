# Phiếu quyết định cho nhóm CaliSTIX, ngày 16/12/2026

**DỰ THẢO. Chưa ký, chưa phê duyệt G3, không phải tệp mở E0.** Nhóm đã xem số liệu pilot, các nguồn lỗi và thống kê dev. Đây là đề xuất cho lượt mới; không được mô tả như đăng ký trước pilot. Nếu có bản đã ký từ trước thì đối chiếu và ưu tiên bản đó.

## Tám nhãn đề xuất

Mục tiêu là kiểm tra khả năng nhận diện chủ thể, hoạt động, công cụ và dấu vết để người phân tích truy nguyên bằng chứng. Danh sách không được dùng để thu hẹp bộ 21 nhãn khi chấm điểm.

| Nhãn | Căn cứ và tình huống cần phân biệt |
|---|---|
| threat-actor | Chủ thể bị quy kết trong văn bản; phân biệt với đơn vị bị nhắm tới. |
| identity | Tổ chức, cá nhân được nêu; không gán vai trò tác nhân khi không có căn cứ. |
| attack-pattern | Cách thức hoạt động được mô tả; tách tên phần mềm khỏi mô tả hành vi. |
| vulnerability | Đối tượng lỗ hổng được nhắc tới; giữ toàn bộ biên định danh. |
| malware | Tên phần mềm độc hại trong ngữ cảnh; đối chiếu với tool và file. |
| tool | Tên công cụ được đề cập; không đổi nhãn chỉ vì bối cảnh bất lợi. |
| file | Tên hoặc đường dẫn tệp cần giữ nguyên ranh giới; phân biệt với họ phần mềm. |
| indicator | Dấu hiệu theo hướng dẫn gán nhãn của dự án; không mặc định mọi địa chỉ đều là indicator. |

## Các quyết định đề xuất

1. Dùng [giao thức tham chiếu](../../vendor/p3/configs/transformer_protocol.json) cho chín lượt chính thức. Không thay đổi Gold, split hay bộ chấm. Tách riêng đánh giá độ nhạy SecureBERT ở 1.024 token. Báo cáo từng seed, trung bình, độ lệch chuẩn, thời gian, VRAM và chi phí suy luận. Giữ 3 seed 1/42/2026 cho so sánh chính.
2. Kiểm tra 120 mẫu gốc cùng 16 ca lỗi và 8 sự kiện chồng vị trí. Đề xuất ưu tiên quy tắc SecureBERT tái tạo đúng vết nhãn cũ trên mẫu, kết hợp bộ giải mã đã sửa. Cần kiểm lại trên mã huấn luyện thật trước khi chọn. BERT cần duyệt 13 ca và 6 thay đổi ngoài nhãn; kiểm tra độc lập trên văn bản chưa dùng để xây quy tắc. Không tự sửa Gold, không loại ca khó.
3. Duyệt riêng 287 chỗ cùng biên nhưng khác nhãn. Hai người đối chiếu độc lập ngữ cảnh và quy ước nguồn, ghi nhãn đề xuất hoặc chưa phân giải, người thứ ba rà soát bất đồng. Không dùng biểu quyết tự động thay cho chữ ký. Dùng kết quả để mô tả hạn chế của nguồn cũ và hoàn thiện hướng dẫn cho tập mới.
4. Rà soát 34 báo cáo dự kiến theo 25 nhóm sơ bộ. Phân biệt câu khuôn mẫu dùng chung với bản sao cùng vụ việc; tra nguồn và quan hệ giữa các báo cáo. Chốt nhóm theo nguồn trước khi xem dự đoán. Lưu nhật ký quyết định loại hoặc giữ. Không coi số nhóm là số quan sát độc lập đã xác minh.
5. Với tập ngoài, dùng đúng các nhãn có định nghĩa tương thích được chốt trước khi xem điểm. Nếu cần kết luận đủ 21 nhãn, gán lại độc lập đủ 21 loại theo hướng dẫn chung và lưu vết phân xử. Không quy loại không được gán nhãn thành âm tính. Khóa văn bản, nhãn, ánh xạ, quy tắc gộp và hàm băm trước khi mở điểm. Không dùng tập này để chỉnh ngưỡng hoặc chọn checkpoint.
6. Phép so sánh chính cho pilot: cùng trọng số seed 1, cắt 256 so với trượt 256/128. Nếu có Gold đủ điều kiện, tính chênh lệch Micro-F1 ghép cặp và khoảng tin cậy bằng tái lấy mẫu theo cụm báo cáo, báo số cụm, độ bao phủ và điểm theo nhãn. So sánh này tách khỏi câu hỏi xếp hạng ba mô hình E0.

## Hồ sơ thực tế còn thiếu

Mẫu G0_G1_G2_APPROVAL_TEMPLATE ngày 17/11 của gói bàn giao nêu rõ ba người phải xác nhận riêng; tệp cấu hình rút gọn chỉ liệt kê hai vai trò. Chưa có bằng chứng đủ ba xác nhận cá nhân.

- Người 1: xác nhận phiên bản giao thức, nguồn 8 nhãn, C1–C5 và bộ chấm.
- Người 2: bàn giao phiên bản huấn luyện thực, sai khác mã, manifest và bằng chứng kiểm thử tương ứng.
- Người 3: duyệt vết token, quy tắc biên, mặt nạ mất mát và nêu quyết định cho các trường hợp ngoại lệ.

Chỉ chuyển G3 khi có bản TEAM_PROTOCOL_LOCK_v1.1 đã ký, key_labels_approval_v1.1 được duyệt, bộ bằng chứng G0–G2 được chấp nhận và gate_approval được ba người xác nhận, qua bộ kiểm tra G3 gốc. Không dùng tập tin này thay cho các hồ sơ đó.
