# Hướng dẫn đọc mã nguồn CaliSTIX

Mục đích: giúp giảng viên hiểu nhóm làm gì, luồng dữ liệu và cách kiểm chứng sản phẩm mà không phải đọc toàn bộ code cùng lúc.

| Thứ tự | Mã nguồn / thư mục | Nội dung cần xem |
|---|---|---|
| 1 | `run_demo.py` | Điểm vào, kiểm tra tài sản, điều phối 2 mô hình và 5 chế độ fusion, xuất kết quả. |
| 2 | `document_io.py` | Đọc Word/TXT/PDF, chia đoạn theo giới hạn token, không bỏ ký tự. |
| 3 | `archive_utils.py` | SHA-256, CRC, an toàn đường dẫn giải nén, phát hiện thiếu checkpoint. |
| 4 | P3: `p3_integration/spacy_adapter.py` | Người 1: nạp spaCy seed 1, kiểm manifest và taxonomy, chuyển offset cửa sổ về văn bản gốc. |
| 5 | P3: `models/spacy_seed1/` | Checkpoint model-best và hồ sơ huấn luyện spaCy lịch sử. |
| 6 | P2: `pilot_config.json`, `common.py` | Người 2: nhãn BIO, cấu hình pilot, encode, alignment, decode và xác thực span. |
| 7 | P2: `transformer_ner.py` | Predictor: nạp safetensors/tokenizer local, kiểm label ordering, forward pass và argmax BIO. |
| 8 | P2: `scripts/decoder_roberta.py` | Quy tắc chuyển chuỗi nhãn BIO về thực thể có start/end. |
| 9 | P3: `p3_integration/decoder.py` | Người 3: bridge sliding-window, global ordinal và dual offsets; không phải đường inference pilot 256 token của demo hiện tại. |
| 10 | P3: `p3_integration/fusion.py` | Hợp chính xác theo (doc_id,start,end,label), family vote, conflict, kiểm điều kiện Majority. |
| 11 | P3: `verify.py`, `tests/` | Kiểm chứng tính toàn vẹn, kiểm thử phần mềm và inference spaCy của gói gốc. |

Các đường dẫn P2/P3 là tương đối từ thư mục nguồn tìm được bởi `--prepare-only`. Chỉ dẫn dựa trên hồ sơ bàn giao và API đọc được, chưa kiểm tra lại cấu trúc ZIP thật trong phiên này. Nếu có ZIP nguồn P1 riêng, được giải nén ở `p1_supplementary/` để xem thêm. Không coi phần checkpoint P1 trong P3 là đầy đủ mã huấn luyện P1.

## Luồng xử lý
Tài liệu → raw text → spaCy và RoBERTa pilot → entity spans trên cùng raw text → P3 fusion → JSON/CSV + receipt. 21 loại thực thể, 43 nhãn BIO. Gold và evaluator không thay đổi. Không sử dụng dữ liệu kiểm thử để chọn model.

## Các điểm cần kiểm tra
- Đầu vào và SHA raw text khớp giữa hai mô hình.
- Mọi thực thể đều thỏa `text[start:end] == entity.text`.
- Union giữ span khác biên/nhãn và ghi conflict; không tự xóa bất đồng.
- Majority yêu cầu ít nhất ba họ model hợp lệ; không nhân phiếu từ hai decoder cùng encoder.
- CRF chưa có checkpoint được xác minh; không tạo trọng số giả.
- P2 pilot mới 250/3526 bước; kết quả dev lịch sử P=21,51%, R=9,42%, Micro-F1=13,10%, Macro-F1=4,18%. P3 báo 40 tests PASS lịch sử. Không phải kết quả chạy lại của kit.

## Nguồn đọc thêm
`BAO_CAO_TONG_HOP_SAN_PHAM_CALISTIX.docx` trình bày tổng quan kiến trúc, kết quả và giới hạn. `CALISTIX_RUN_DEMO.ipynb` là đường chạy Colab thay thế, có cùng điều kiện ZIP gốc. Đọc receipt, manifest, cấu hình và log trong các gói thành viên để kiểm chứng số liệu.
