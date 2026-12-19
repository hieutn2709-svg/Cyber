# Ma trận hợp nhất Tier 2 – CaliSTIX (nghiên cứu)

| Thành viên | Đã có / vai trò | Đã nối vào pipeline | Trạng thái và chặn | 
|---|---|---|---|
| Người 1 | `model-best` spaCy 3 seed (1/42/2026); frozen Train/Dev/Testcase; evaluator exact entity-level SHA b7d164... | **Chạy suy luận được** với `SpacyAdapter`, no-confidence; chấm lại Dev từ checkpoint bằng evaluator nguyên vẹn | VERIFIED_IN_SCOPE. Không phải production checkpoint/score beam; Dev đã dùng chọn checkpoint; không có holdout mới. |
| Người 2 | Mã tham chiếu ContextualNERModel, CRF, tokenizer/window và prediction pilot E0/E1 trên synthetic50 | **Có adapter nạp checkpoint E0 Softmax riêng**, kiểm 43 BIO tags, local checkpoint, tokenizer fast, windows token, char offsets; pilot JSONL dùng chẩn đoán | `checkpoint_dir` với backbone/tokenizer/head.pt **chưa có**; E0 G3 chưa mở, chưa thể tuyên bố runtime Transformer đã chạy. CRF/E1 NOT_OPEN. |
| Người 3 | Quy ước schema, offset, audit CRF/BIO, dữ liệu G2R và bảng lỗi | `contracts.py`, `reconcile.py` giữ conflict, `inspect-runb` không dùng chọn model, bằng chứng G2R + scripts đọc được | Review patch G2 vẫn REQUEST_CHANGES/NO-GO; không tự sửa BIO production hay tin cậy score đã calibration. |

## Điểm chung

- `source:sent_id` là **khóa câu** tạm dùng cho exact evaluator, không phải document ID gốc.
- Gold và output giữ raw Unicode Python code-point; `start` 0-based inclusive, `end` exclusive. `text[start:end]` khớp mặt chữ.
- Nhãn: đúng 21 taxonomy CTI; không gộp/đổi; 43 BIO tags chỉ thuộc mô hình token-level.
- Mỗi record có raw `text`, `sentence_key`, `document_key_type`, `original_document_id_available=false`, `predictions` và `run/diagnostics`.
- Trên spaCy handover không có confidence => `value=null`, `is_calibrated=false`; **không** gửi sang Tier 3.
- E0 Softmax emission score != calibrated span posterior; CRF mean softmax tags != CRF posterior.
- Run B synthetic50 chỉ diagnostic. B/C/Phase 3 và Dev/val_select_phase2 không trộn.

## Tách hai giao thức spaCy

1. **Full sentence** là giao thức đã replay chính xác trên Dev (3 seed, 1.385/1.385 câu mỗi seed). Đây là mặc định của CLI.
2. **Character sliding window 2.000/300** là một adapter nghiên cứu tái hiện kích thước cửa sổ được biết, nhưng không sao chép beam score/merge riêng của production. Chạy với `--spacy-windowed` và đánh giá riêng; **không** coi F1 tương đương.

## Chính sách hòa giải

`reconcile_strict` chỉ exact-dedup `(start,end,label)` trong cùng `sentence_key`/raw text; cùng biên nhưng khác nhãn được giữ thành `unresolved_conflicts`. Không voting mặc định, không gộp fragment gần nhau, không chọn nhãn bằng confidence tự suy. Tất cả kết quả reconciliation là **diagnostic-only**, không đi vào production.
