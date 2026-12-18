# CaliSTIX P2-R1 · Phiếu AI và phân tích độ nhạy, 18/12/2026

Ba lượt đọc độc lập theo vai trò cho mỗi phiếu, cùng nền tảng AI. Chưa có xác nhận của người ở hai hồ sơ chính thức; G3 NO_GO. Đây là phụ lục cho bản dựng lại 928cfc6, không thay đổi manifest hay nhãn.

- [Phiếu giao thức đã điền](AI_TEAM_PROTOCOL_LOCK_v1.1.json): 3/3 ủng hộ có điều kiện. Chính sách biên BERT được đề xuất sau khi thấy lỗi; cần công bố việc này. Phép kiểm 120 mẫu không tự bao phủ những ngoại lệ ấy.
- [Phiếu tám nhãn](AI_key_labels_approval_v1.1.json): 3/3 ủng hộ cho phân tích phụ; vẫn tính đủ 21 loại. Mỗi phiếu ghi mã băm mẫu, nội dung nhận xét, điều kiện và căn cứ của từng lượt đọc [phương pháp](protocol.json), [mô hình](model.json), [giao diện](trace.json).
- Hai lượt rà nguồn [S1](sources_1.json), [S2](sources_2.json) kiểm 34 mã văn bản, [đánh giá 5 cặp](source_adjudication.csv), nhất trí 4 cặp. Không đo đồng thuận trên toàn bộ 561 cặp. A16 và A20 có liên hệ trích dẫn nhưng khác chiến dịch. [Phương án chính](external_candidates.csv) giữ chung khi tái lấy mẫu, phương án độ nhạy tách riêng (28 và 29 cụm dự kiến). Chưa gán nhãn, chưa chấm hoặc chứng minh độc lập.
- [Thử T4 trên đầu vào giả lập](CaliSTIX_R1_GPU_Check.ipynb) thử kích thước 8 × 512 ở FP32, lưu trạng thái rồi so sánh bước kế tiếp trực tiếp và sau khôi phục (loss, norm, LR, bước, RNG và SHA trọng số đầu phân loại). Mô hình khởi tạo ngẫu nhiên, không dùng Drive và không ghi bằng chứng chính thức. MATCH chỉ so các trường trên, không kiểm mọi tensor hoặc khả năng khôi phục sau mất phiên thực. Không thay cho G0, G3 hoặc E0.

## Kết quả kiểm tra T4 ngày 18/12

[Bản ghi JSON](CaliSTIX_R1_GPU_DIAGNOSTIC.json) có SHA-256 `9676c5cdae9cb8abfa76db92910dd7c0f05a0a09577873cbf44e2d3f5041a505`. Sau khi nhận phiếu AI, đã thử trên Tesla T4, PyTorch 2.14.1+cu130, Transformers 4.57.3. Cả ba khớp các trường tại bước 2; bộ nhớ cấp phát đỉnh do PyTorch ghi nhận lần lượt 6,45 / 6,26 / 7,65 GiB (RoBERTa / BERT / SecureBERT). Tệp được dựng lại từ các trường in trong notebook đã lưu; mã băm khớp từng byte với JSON do Colab tạo. Chỉ dùng dữ liệu tổng hợp và trọng số ngẫu nhiên. Phép kiểm này xử lý yêu cầu thử tải giả lập của AI-M. G0 với trọng số thật vẫn chưa chạy.

## Kết quả bổ sung dùng trong bản thảo

We re-scored the two archived predictions from the same RoBERTa pilot (seed 1, 256-token limit) without retraining. The eight focal types were selected after the pilot for descriptive analysis, not for checkpoint selection. We filtered both references and predictions by type before computing exact span-and-type micro-F1. The 80-character screen flags a development row if it strictly contains a full, case-sensitive training row of at least 80 characters.

| Dev slice | Rows | Gold | Prefix | Sliding | Difference (pp) |
|---|---:|---:|---:|---:|---:|
| All types | 1,385 | 5,359 | 40.78 | 55.48 | +14.70 |
| Eight focal types | 1,385 | 4,392 | 40.21 | 53.57 | +13.36 |
| Other 13 types | 1,385 | 967 | 43.28 | 63.59 | +20.31 |
| Eight types, flagged rows | 30 | 2,493 | 15.77 | 50.03 | +34.26 |
| Eight types, remaining rows | 1,355 | 1,899 | 57.85 | 57.85 | 0.00 |

All 19 rows with changed predictions were in the flagged APTNER subset. Only one of the 1,355 remaining rows needed more than one window. Thus, this comparison cannot disentangle text reuse from length or source. It does not show that the intervention fails on novel long reports or that memorization caused the gain. The 2,493 focal annotations on flagged rows include 1,849 fully contained in matched segments. The former count is at row level and the latter at span level. All 326 development file mentions come from APTNER; 129 of 141 indicator mentions come from CyNER. Report support and source alongside type-level scores.

[Phân tầng theo nguồn](pilot_slices.csv) · [Từng nhãn](pilot_per_label.csv) · [Số dòng và thực thể](label_support.csv) · [Định danh pilot](pilot_scope.json). Nhãn không có Gold hoặc dự đoán để trống các chỉ số khi cả hai cùng vắng. Dùng kit/ và archive/ từ bản Replay riêng ngày 16/12 với mã trên nhánh hiện tại; từ thư mục gốc, chạy:

    P2_INPUTS=/path/to/replay python -B calistix/scripts/r1_pilot_check.py --out /new/output/path

Không dùng gói R1 thay cho Replay ở bước chấm lại: dự đoán pilot chỉ có trong Replay riêng. Không tính khoảng tin cậy theo dòng khi chưa có mã báo cáo gốc.
