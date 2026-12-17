# CaliSTIX: bản tham chiếu AI và kiểm tra trước E0, ngày 17/12/2026

**Đã áp dụng phương án được duyệt cho phân tích thăm dò. G3 chưa được thông qua. Không chạy E0.** Dữ liệu gốc, bộ chấm và dự đoán pilot ngày 13/12 giữ nguyên. [Bản thảo](../../paper/context_coverage_results.md) · [Danh mục bằng chứng](summary/reference_manifest.json) · [Điều kiện G3](summary/readiness.json).

## Phạm vi của quyết định

Bản tham chiếu dùng 383 đề xuất AI trên 423 dòng và giữ nhãn nguồn ở 40 dòng còn lại. Khóa ghép gồm tập dữ liệu, mã nguồn và câu, vị trí đầu, vị trí cuối. Bốn ca trùng giữa phiếu bất đồng và mẫu G2, một ca lặp ở hai bộ tách token. Cả năm có cùng quyết định. Trong 418 vị trí riêng, có 378 đề xuất: 178 giống nhãn nguồn, 199 khác trên tập phát triển (dev), 1 khác trên tập huấn luyện. Ghi riêng ca huấn luyện, không tạo dữ liệu huấn luyện mới. Không dùng phiếu AI làm chữ ký hay nhãn do con người xác nhận.

## Chấm lại trên cùng 5.359 thực thể dev

| Tham chiếu | Số vị trí dev đổi loại | Đoạn đầu | Cửa sổ trượt | Chênh lệch, điểm % |
|---|---:|---:|---:|---:|
| Nhãn gốc | 0 | 40,78% | 55,48% | +14,70 |
| Chỉ phiếu 287 bất đồng | 168 | 40,90% | 56,10% | +15,20 |
| Gộp cả ba phiếu | 199 | 40,88% | 56,11% | +15,23 |

[Micro-F1, Macro-F1 và số đếm](summary/paired_scores.csv) · [Kết quả 21 nhãn](summary/per_label.csv). Tại 199 vị trí, phương án trượt có 56 dự đoán từ sai thành đúng, 21 từ đúng thành sai và 122 không đổi trạng thái; phương án đọc đoạn đầu lần lượt là 9, 5, 185. Hai lần chấm dùng cùng trọng số và dự đoán. Bản tham chiếu gộp thêm 31 vị trí so với phân tích bất đồng nên [cận của lần trước](../2026-12-16/ai_review/README.md) không áp dụng trực tiếp cho phương án gộp. Số 56,11% cũng xuất hiện ở phép thử chỉ lấy nhất trí tuyệt đối ngày 16/12; khi đó chỉ đổi 154 vị trí, điểm đoạn đầu là 40,90%.

## Kiểm tra G2 trên dữ liệu gốc

Đã dùng lại hai gói ZIP riêng, kiểm tra SHA-256, tái tạo bảy tệp phiếu và hai tệp kết quả AI. Năm tệp kiểm tra G0–G2 tái lập trên CPU cũng khớp bản lưu. G0 là kiểm tra hồ sơ GPU cũ. Bước kiểm bổ sung giữ lại cả số lần xuất hiện của mỗi thực thể khi giải mã BIO trên mọi cửa sổ 512/128. Phép kiểm không dùng dự đoán mô hình.

| Bộ tách token | Khôi phục được | Trường hợp thừa hoặc lặp | Cần xem xét |
|---|---:|---:|---|
| RoBERTa | 34.271 | 0 | Xác nhận đúng mã giải mã dùng khi huấn luyện |
| BERT gốc | 34.258 | 0 | 10 lỗi train và 3 lỗi dev |
| BERT thử mở rộng biên | 34.271 | 0 | 44 vị trí token chuyển từ bỏ qua sang có nhãn |
| SecureBERT, cả hai quy tắc | 34.271 mỗi cách | 0 | 38 token ngoài thực thể và 1 token trong thực thể đổi cách tính mất mát |

[Đếm theo từng tập](window_check/g2_counts.csv) · [Các thay đổi mặt nạ](window_check/g2_mask_delta.csv). Không thấy chọn sai cửa sổ phụ trách hoặc ghi nhãn nhầm ở cửa sổ khác. Giải mã đúng nhãn đã biết không chứng minh dự đoán đúng và chưa đủ nghiệm thu bản mã huấn luyện.

## Sắp xếp dữ liệu ngoài và hồ sơ G3

[34 văn bản đã kiểm SHA](summary/external_register.csv) được lưu theo [28 nhóm dự kiến](summary/external_blocks.csv), thay cho 25 nhóm sàng lọc bằng chuỗi từ ban đầu. Bảy bài thuộc A02/A05/A12, A16/A20 và A24/A25 cần xác minh nguồn; tạm giữ chung từng nhóm. Chưa xem nhãn hoặc chấm điểm ngoài, chưa xác minh độc lập. Nguồn: [danh mục AnnoCTR](../2026-12-16/external_inputs.json). Cần chốt cách ánh xạ nhãn và phạm vi gán nhãn trước khi đánh giá.

Đã đối chiếu [chín cấu hình dự kiến](summary/e0_plan_only.csv) với ma trận bàn giao. Chúng chỉ là kế hoạch. Mẫu phê duyệt ngày 17/11 yêu cầu ba xác nhận riêng mặc dù [cấu hình rút gọn](../../vendor/p3/configs/transformer_protocol.json) ghi hai vai trò. Chưa thấy mã kiểm tra gốc hay bộ hồ sơ đã ký trong các nguồn kiểm tra. Không chạy được lệnh verify_gate.py; không dùng kiểm kê này để thay thế. Thứ tự cần thiết:

1. Khôi phục bản phát hành P2 gồm mã huấn luyện, scripts/verify_gate.py, scripts/prepare_gate_approval.py, scripts/run_e0_9runs.sh, E0_CONFIG_PARITY_CHECK.csv và package_manifest.json.
2. Duyệt các lựa chọn G2, kiểm tra lại trên bản phát hành. Nhóm xác nhận giao thức và [tám nhãn đề xuất](../2026-12-16/protocol_review.md) trong TEAM_PROTOCOL_LOCK_v1.1.json và key_labels_approval_v1.1.json theo mẫu thực.
3. Khi đủ điều kiện G0–G2 và hai hồ sơ trên, dùng công cụ gốc để lập phiếu chờ, thu đủ xác nhận thật trong results/gate_approval.json và chạy bộ kiểm tra G3. Chỉ khởi động GPU khi bộ kiểm tra gốc báo PASS.

## Tái lập

Từ thư mục gốc kho mã, dùng Python 3.12 và hai gói ZIP riêng theo [mã SHA-256](summary/reference_manifest.json). Chọn đường dẫn đầu ra mới bên ngoài Git.

```bash
python -B calistix/scripts/build_reference.py --review CaliSTIX_Phieu_AI_16122026.zip --replay CaliSTIX_Replay_16122026.zip --out reference_17
```

Chương trình tạo thư mục private/ và summary/. Để lặp lại bước G2 bổ sung, dùng tokenizers 0.22.1 và NumPy, giải nén gói Replay vào thư mục replay/ sau khi kiểm SHA rồi chạy:

```bash
python -B calistix/scripts/check_window_labels.py --kit replay/kit --archive replay/archive --out reference_17/window_check
```

Không đưa thư mục private/ hoặc hai ZIP đầu vào lên Git. Phần mềm chỉ tạo dữ liệu phân tích, không sửa thông tin nghiệm thu.
