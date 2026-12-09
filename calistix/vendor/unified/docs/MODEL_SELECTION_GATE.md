# Điều kiện tích hợp mô hình Tier 2 vào hệ thống CTI Pentad

**Trạng thái ngay lúc bàn giao: G3 NO-GO, production NO-GO.**

1. Người 1 xác nhận signed Protocol Lock v1.1, 8 nhãn trọng yếu và đánh giá C1–C5.
2. Người 2 xuất **checkpoint thực** E0 512/128, model/tokenizer revision, full SHA-256, train/dev/evaluator hash, env, commands, log và kết quả G2 theo đúng release được duyệt.
3. Người 3 kiểm tra G2 Gold→BIO alignment, patch diff/parity và 13 BERT / 8 conflicts. Không suy tần suất lỗi CRF từ Gold alignment.
4. E0 trước tiên hoàn thành 3 seed 1/42/2026 trên cùng exact evaluator + same split, per-label P/R/F1/TP/FP/FN, VRAM/time/latency/size. Cấu hình triển vọng xác nhận 5 seed. Không dùng synthetic50 chọn model.
5. Cổng screening: mean micro F1 +>=1.0 điểm so baseline cùng giao thức; macro F1 không giảm >1.0 điểm; mỗi nhãn trọng yếu không giảm >5.0 điểm. Phải có chứng cứ và kiểm tra độ ổn định chứ không chỉ một seed.
6. Holdout độc lập mới cần được đóng băng trước khi chọn mô hình tích hợp. `val_calibration_phase2` không dùng chọn checkpoint, `val_select_phase2` không được gọi là holdout sạch.
7. P2 E1/CRF cần protocol, frozen-emissions replay tách biệt với head+loss comparison, prior GO và decoder trace/inference parity. Không train CRF/SpanMarker/weighted loss khi NO-GO.
8. Chỉ khi Tier 3 có raw score hợp lệ và được calibration theo quy trình, Tier 4/5 contract/offset và rollback được xác nhận mới được cân nhắc thay Tier 2 trong production.

**Không được lấy kết quả bản project này làm chữ ký/phê duyệt tự động.**
