# CaliSTIX — P3 Decoding & Ensemble Integration Ready

**25/11/2026 | RESEARCH DEMO ONLY | G3 NO-GO**

Gói tích hợp độc lập Tier 2, không sửa production, Gold, split, taxonomy, evaluator hay trainer Người 2. Không huấn luyện E0. Không sử dụng testcase để chọn mô hình, threshold hoặc trọng số.

## 1. Thành phần và trạng thái

| Thành phần | Trạng thái |
|---|---|
| spaCy tok2vec Người 1, seed 1 | CHECKPOINT_AVAILABLE; inference thực đã chạy CPU |
| Transformer Người 2 | CHECKPOINT_NOT_AVAILABLE trong phạm vi hồ sơ đã tìm; nhận prediction envelope hoặc logits/token windows có provenance |
| Transformer + CRF | NOT_AVAILABLE; không có checkpoint/transition matrix/tokenizer binding đã huấn luyện được xác minh |
| Softmax BIO / dual offsets / global ordinal | Source kế thừa trainer B; wrapper synthetic tests PASS, chưa thử tokenizer thực trong gói này |
| Owner/fragment masks | Diagnostic Gold-only, synthetic tests PASS; không sử dụng để ràng buộc inference |
| Fusion | Single, Union, Majority, Comparison, Conflict Reporting; test synthetic PASS |
| Weighted voting | NOT_ENABLED; không có trọng số được phê duyệt từ tập phát triển độc lập |
| Confidence | UNCALIBRATED; confidence=null; production_eligible=false |

`logs/CHECKPOINT_INVENTORY.json` ghi phạm vi tìm checkpoint; không tuyên bố đã tìm toàn bộ Drive hoặc mọi archive lồng sâu. Không có CRF checkpoint nên không chạy Viterbi và không tạo transition matrix ngẫu nhiên. `decode_crf()` fail-loud. Nếu Người 2 cung cấp CRF sau này, cần kiểm chứng checkpoint + trained transition/start/end weights, encoder revision, tokenizer fingerprint, BIO ordering, emission head, transition orientation, masking/window policy và kết quả thực tế trước khi viết adapter. Softmax và CRF dùng cùng encoder không phải hai phiếu độc lập.

## 2. Chạy nhanh (Windows hoặc Linux)

Giải nén ZIP vào thư mục riêng, mở terminal ở thư mục chứa README. Python 3.13 được kiểm thử, máy CPU đủ chạy checkpoint spaCy. Cài requirements nếu môi trường chưa có; không tự tải mô hình khi inference.

```bash
python -m pip install -r requirements.txt
python verify.py
python -m pytest -q
python -m p3_integration spacy --text-file examples/real_spacy_text.txt --doc-id demo:new --out output/spacy.json
python -m p3_integration fuse --input output/spacy.json --method union --out output/union.json
python -m p3_integration fuse --input output/spacy.json --method single --single-model person1_spacy --out output/single.json
python -m p3_integration fuse --input output/spacy.json --method majority --out output/majority.json
python -m p3_integration decode --input examples/synthetic_decode_input.json --receipt output/decoder_receipt.json --out output/decoder_result.json
```

Mỗi đường dẫn output/receipt phải mới (không ghi đè), dùng tên mới hoặc thư mục mới cho lần chạy sau. CLI `fuse` trả JSON trạng thái BLOCKED nếu thiếu điều kiện; ứng dụng tích hợp phải kiểm tra status, không suy ra PASS từ exit code. Decoder lỗi kỹ thuật ghi receipt BLOCKED và ném exception. Các `examples/synthetic_*` là fixture, không phải dự đoán thật. `examples/real_spacy_*` dùng checkpoint thật, văn bản demo mới không có Gold, không báo F1 từ văn bản đó.

**Lưu ý môi trường:** checkpoint seed 1 huấn luyện bằng spaCy 3.8.16, kiểm thử gói bằng spaCy 3.8.11, phát cảnh báo tương thích W095 nhưng chạy thành công. Đây không phải requalification môi trường Colab hoặc cam kết parity metric với môi trường training. `requirements.txt` dùng phiên bản kiểm thử cục bộ; nếu nhóm có môi trường lịch sử 3.8.16 thì dùng môi trường đó và chạy lại test. Không có `transformers` hoặc tokenizer assets trong môi trường/gói mới; `tokenize_windows()` cần tokenizer fast đã được Người 2 load/verify trong môi trường của họ.

## 3. API chính (Python)

```python
from p3_integration import fuse_predictions, model_output
from p3_integration.spacy_adapter import SpacyAdapter

text = 'APT28 used PlugX malware in Ukraine.'
doc_id = 'demo:1'
p1 = SpacyAdapter().predict(doc_id, text)
result = fuse_predictions([p1], text, method='union')
print(result['status'], result['entities'])
```

Truyền prediction từ Người 2 qua `model_output(doc_id, text, model_id, predictions, model_family=..., checkpoint_id=..., origin=..., provenance=...)`. Với dữ liệu thực, các giá trị này phải do Người 2 cung cấp từ release/checkpoint/receipt thật, không dùng chuỗi fixture. `predictions` là danh sách dict có `start`, `end`, `label`, tùy chọn `doc_id`, `text`, token evidence và metadata khác. `model_output` tạo envelope bao gồm input SHA. `origin` là REAL_INFERENCE, SAVED_PREDICTIONS hoặc SYNTHETIC_TEST; không trộn fixture với kết quả thật. Kiểu doc_id là khóa câu `<source>:<sent_id>` nếu dùng corpus, hoặc ID riêng của văn bản demo. Không dùng original document ID thay thế sentence key.

Định dạng envelope (ví dụ đầy đủ trong `examples/synthetic_before.json`):
- doc_id, input_sha256 (SHA-256 UTF-8 raw text), model_id, model_family, checkpoint_id, status, origin, provenance, predictions.
- Status AVAILABLE có thể có predictions=[] (model đã chạy, không tìm thấy entity). NOT_AVAILABLE/BLOCKED/FAILED phải có predictions=[] (không được tính là phiếu chống).
- Dùng model_id `person1_spacy`, `person2_transformer`, `person3_crf`. Có thể thêm model_id riêng cho mô hình thứ ba thực sự đã huấn luyện độc lập.
- `provenance.encoder`: `roberta`, `bert`, `securebert` với Transformer. Hai decoder của cùng encoder sẽ được xếp cùng nhóm phiếu nếu encoder khai báo đúng. Cùng checkpoint_id không được khai thành hai family khác nhau. Cùng họ spaCy không coi các seed là mô hình độc lập hoàn toàn.
- Với majority trên kết quả thực, cần `provenance.independent_training_evidence` là tham chiếu hồ sơ huấn luyện độc lập của từng model. Đây là điều kiện khai báo, không phải xác minh tự động tính độc lập thống kê hoặc checkpoint. Người tích hợp phải kiểm tra tài liệu nguồn. Không khai giả evidence để vượt gate.

`fuse_predictions(predictions, text)` cũng nhận danh sách entity phẳng, mỗi entity kèm đầy đủ metadata model như trên; hoặc sử dụng `model_registry=[...]` để truyền metadata model và thể hiện cả model đã chạy nhưng trả rỗng/missing. Không truyền `model_registry` nếu đã dùng list envelope. Một lần gọi xử lý một raw text/doc_id. Với danh sách rỗng hoàn toàn, cung cấp doc_id; kết quả BLOCKED nếu không có model AVAILABLE.

### Chế độ fusion

| method | Hành vi |
|---|---|
| single | Chọn `single_model`; không fallback âm thầm |
| union | Hợp theo (doc_id,start,end,label); giữ tất cả span khác label/biên, xuất cảnh báo nếu thiếu model |
| majority | Phiếu chính xác theo tuple; ít nhất 3 family được khai báo riêng, đủ model bắt buộc, không nhiều biến thể trong cùng family; threshold floor(N/2)+1. Không tự giảm ngưỡng khi thiếu model |
| comparison | `comparison` chứa ma trận có/không theo model đã chạy; `entities=[]` vì không phải fused prediction |
| conflict_reporting | `conflicts` và `duplicate_inputs`; không xuất fused predictions |

Mặc định required_models=(person1_spacy,person2_transformer), optional_models=(person3_crf,). Không bắt buộc phải có CRF nếu một nguồn độc lập khác hợp lệ được cung cấp cho Majority. Thiếu required → Union/Single/Comparison có trạng thái PARTIAL_MISSING_MODELS nếu vẫn thực hiện được; Majority → BLOCKED. Missing optional luôn được báo. `required_models` có thể chỉ định rõ trong API/CLI để chạy demo một nguồn, không tuyên bố ensemble đầy đủ.

Output `entities` có đúng các field yêu cầu: doc_id, start, end, label, text, source_models, vote_count, conflict_status, fusion_method, confidence_status; thêm `confidence=null` và `source_evidence`. `vote_count` là số family khác nhau hỗ trợ, không phải xác suất. Các phiếu cùng span nhưng khác label không cộng chung. Duplicate cùng model không tăng phiếu; raw evidence giữ nguyên. Các span chồng lấn/khác label được giữ trong Union và có conflict ledger; không chạy greedy NMS hoặc production Tier4. Không tự hợp nhất hai span gần nhau. Chỉ exact tuple dedup trong fusion, còn decoder kỹ thuật BLOCK nếu có duplicate/overlap span.

## 4. Decoder bridge (Người 2)

```python
from p3_integration import BIO
from p3_integration.decoder import tokenize_windows, decode_windows, owner_fragment_audit
```

`tokenize_windows(tokenizer, text, verified_fingerprint)` tạo reference không truncate và các windows 512/128. Tokenizer phải được load và kiểm fingerprint bằng công cụ của Người 2; wrapper không tự chứng thực asset qua một chuỗi hash. Chạy model đã được phép sử dụng để lấy emission logits đúng thứ tự windows, mỗi logits shape `[tokens_in_window, 43]` hoặc right-padded, BIO ordering phải đúng `configs/bio_mapping.json`. Không lấy emissions của encoder/checkpoint khác. Gọi `decode_windows(text, windows, reference, logits, encoder=..., bio=BIO, tokenizer_fingerprint=..., doc_id=..., model_id=..., model_family=..., checkpoint_id=..., origin=..., receipt=...)`. Hàm trả envelope dùng thẳng cho fusion. Không huấn luyện hay load checkpoint tự động. Nếu checkpoint P2 chưa có, dùng giao diện tiếp nhận predictions từ release research đã được phép, hoặc để NOT_AVAILABLE; không dùng model ngẫu nhiên.

- RoBERTa: raw offsets + I-overlap decoder.
- BERT: raw offsets + BERT decoder nguyên bản; 13 Gold lịch sử vẫn FAIL/chờ quyết định, không được miễn tự động.
- SecureBERT: trim leading Unicode whitespace theo đúng source B + I-overlap decoder.
- Reference sequence và overflow schedule được kiểm chứng, chỉ equal-mean logits giữa occurrence của cùng ordinal; không dùng offset/token ID như identity duy nhất. Distinct ordinals cùng offset được giữ riêng. Raw/effective collision ledger và token disagreement được ghi; REPORT_ONLY với disagreement cùng ordinal. NaN/Inf, identity/mask/offset sai, decoded overlap/duplicate → BLOCK.
- `owner_fragment_audit(...)` nhận Gold chỉ để kiểm toán owner, ignore mask -100, missing/extra/duplicate trước dedup; không dùng Gold cho inference.
- Các test decoder sử dụng synthetic token records/logits, không chứng minh compatibility với mọi tokenizer thật hoặc pretrained Transformer.

## 5. Canonical evaluator

`p3_integration.evaluator.score_fused(rows)` gọi trực tiếp bản `tier2_eval_independent.py` nguyên byte từ Người 1; SHA b7d164107b2f997772dcdf236a4a7d8182244b5842bfe1a234a062a7cee1a4a6. Mỗi row chứa `doc_id`, `text`, `gold` (triples start,end,label), `fusion` (kết quả fuse). Không tính ensemble metric cho BLOCKED/PARTIAL_MISSING_MODELS. Với một model, chỉ định required_models đúng mục đích trước khi chạy. So sánh/Conflict Reporting không phải prediction set; không chấm như kết quả NER. Không dùng ví dụ synthetic làm điểm thực nghiệm hay chọn cấu hình.

## 6. Provenance, test và giới hạn

- `configs/SOURCE_PROVENANCE.json`: SHA source trainer B, các module kế thừa, SHA trước/sau đổi import tuyệt đối thành relative imports (không thay logic vendor); SHA từng file model spaCy và archive Unified nguồn.
- `configs/transformer_protocol.json`, labels và BIO mapping: tham chiếu protocol draft; không cấp quyền training.
- `models/spacy_seed1`: 13 file model-best + metrics/run_info lịch sử. Seed 1 cố định để demo, không chọn lại seed bằng testcase. Metrics lịch sử không phải kết quả của package mới.
- `logs/TESTS.log`, `logs/REAL_SPACY.log`, `logs/CLI_DECODE.log`, `logs/ENVIRONMENT.json`: thực thi cục bộ.
- G3 vẫn NO-GO. Bản này không đóng F1-R1 của trainer B, không thay source Người 2, không nghiệm thu official G2, không phê duyệt ngoại lệ BERT/historical 8. Không yêu cầu prediction E0 thực trước khi mở E0.
