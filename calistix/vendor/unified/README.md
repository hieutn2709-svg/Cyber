# CALISTIX – CTI Pentad Tier 2 Unified Research v1.0 (18/11/2026)

**Một pipeline codebase hợp nhất công việc Người 1 + Người 2 + Người 3. Chạy thật được bằng ba checkpoint spaCy; không giả vờ có checkpoint Transformer đã phê duyệt.**

> **G3 = NO-GO | PRODUCTION = NO-GO | Tier 1/3/4/5: KHÔNG THAY ĐỔI.**

## 1. Cấu trúc

```text
models/spacy/seed_{1,42,2026}/model-best/  # mô hình Người 1, thật, read-only
tier2_unified/spacy_backend.py              # inference 3 seed
vendor/person1_evaluator/                   # evaluator nguyên SHA b7d164...
vendor/person2_reference/                   # mã Transformer/CRF reference, không có checkpoint P2
tier2_unified/transformer_backend.py        # adapter E0 checkpoint P2 khi có
 tier2_unified/contracts.py                 # 21 nhãn, Unicode, sentence-key, schema
 tier2_unified/reconcile.py                 # exact dedup, giữ xung đột; không voting
 tier2_unified/eval_adapter.py              # dùng evaluator Người 1 nguyên vẹn
 evidence/person3/                         # snapshot Run B và G2R review độc lập
 data/                                      # frozen train/dev/synthetic50 + taxonomy
 tests/                                     # kiểm thử offline, không dùng chọn model
 artifacts/verification/                   # output và log kiểm chứng 3 seed
 docs/                                      # giới hạn, gates, provenance, hướng dẫn
```

## 2. Cài đặt (CPU; Python)

```bash
python -m pip install -r requirements.txt
python -m tier2_unified status
python -m tier2_unified predict --backend spacy --seed 1 --input examples/input_sentences.jsonl --output artifacts/my_prediction.jsonl
python -m tier2_unified validate --input artifacts/my_prediction.jsonl --predictions
```

**Không ghi đè** output. Nếu chạy lại, đổi tên file đích. Windows PowerShell dùng chính lệnh `python` (không cần `bash`).

Output mỗi câu: `sentence_key`, `document_key_type=sentence_key`, raw Unicode `text`, `predictions` gồm `start/end/label/text`, confidence có `value=null` đối với spaCy, và provenance/window/diagnostics. Không có native `document_id` gốc; không đủ chứng minh leakage cấp document.

## 3. Reproduce Dev canonical (đã đo)

```bash
python -m tier2_unified predict --seed 1 --backend spacy --input data/dev.jsonl --output artifacts/dev_new_seed1.jsonl
python -m tier2_unified evaluate --gold data/dev.jsonl --predictions artifacts/dev_new_seed1.jsonl --output artifacts/eval_new_seed1.json
```

Mặc định **full sentence**, nên có thể khớp prediction Dev từng câu của handover. 3 seed đã tái tính và **1.385/1.385 câu khớp prediction nguồn mỗi seed**: micro F1 63.93 / 64.23 / 64.30; macro F1 39.56 / 37.69 / 39.63. Dev đã dùng chọn model-best nên không phải holdout sạch.

Thử cửa sổ ký tự kiểu production **chỉ nghiên cứu**:

```bash
python -m tier2_unified predict --seed 1 --spacy-windowed --input data/dev.jsonl --output artifacts/dev_windows_new.jsonl
```

Nó dùng window **2000 ký tự/overlap 300 ký tự** và exact dedup nhưng **không** tái tạo beam score/reconciliation gốc production; đầu ra F1 khác full sentence và phải báo riêng. Không được gọi là production-parity.

## 4. Người 2 – Transformer

Chỉ có mã nguồn tham chiếu và `synthetic50` pilot predictions; **không có checkpoint E0/E1 đã huấn luyện/được G3 duyệt**. Adapter `transformer-e0` nạp checkpoint P2 khi có, với kiểm SHA/label/chính sách không tải Internet. Xem `docs/TRANSFORMER_CHECKPOINT_INTAKE.md`.

Nếu gọi `--backend transformer-e0` không có `--checkpoint-dir`, CLI **FAIL_LOUD**, không sinh dự đoán giả. CRF/E1 NOT_OPEN, SpanMarker NO-GO, Q3 BLOCKED.

## 5. Người 3 – Audit/Decoding/Interface

- Strict schema, offset raw Unicode start inclusive/end exclusive, nhãn 21 canonical, `sentence_key=source:sent_id`.
- Không tự xử lý xung đột nhãn/merge span mơ hồ; lưu audit provenance.
- Các prediction Run B được giữ để chẩn đoán, **không dùng chọn checkpoint/threshold/voting**:

```bash
python -m tier2_unified inspect-runb
```

- G2R 18/11 có 13 BERT / 52 offset new replay cùng memo REQUEST_CHANGES; xem `docs/G2R_GATE_AND_RISKS.md`. Đây không phải full G2 pass.

## 6. Kiểm thử và tính toàn vẹn

```bash
python -m pytest -q tests
python scripts/verify_integrity.py
```

- Checkpoint spaCy tải lên thật, 21 labels và source dataset/evaluator SHA kiểm đủ.
- Test suite có mô hình thật (smoke) và các negative tests; PASS chứng minh phần mềm trong phạm vi, **không** chứng minh độ tin cậy thống kê/khả năng tích hợp.
- spaCy checkpoint train trên v3.8.16, runtime môi trường thử v3.8.11 phát W095; strict reproducibility nên dùng v3.8.16. Tài liệu QA có log raw.
- Script manifest SHA không bao gồm chính manifest để tránh self-hash recursion.

## 7. Trạng thái tích hợp

- **AVAILABLE:** spaCy inference 3 seed, exact evaluator, output schema, validation, strict reconcile, stored diagnostic evidence.
- **BLOCKED:** Transformer trained checkpoint + post-G3 E0 inference parity, E1 CRF gate, Tier 3 confidence, independent holdout, final model adoption/production signoff.

**Đây là artifact tích hợp nghiên cứu của Tier 2, không thay thế 5-tier `cti_pentad.py`.** Không đưa vào hệ thống sản xuất trước khi Người 1 ký GO và các tầng liên quan nghiệm thu interface/confidence/rollback.
