# Cách nạp checkpoint Transformer của Người 2 – không tự tạo trọng số

Gói hiện **không có** Transformer fine-tuned checkpoint đủ để chạy E0/E1 mới. Có mã tham chiếu và prediction pilot synthetic50, không có `head.pt` hay backbone checkpoint hợp lệ cho các thử nghiệm G3.

Khi Người 2 giao, cần thư mục:

```text
P2_CHECKPOINT/
  backbone/          # save_pretrained() – model config + weight files
  tokenizer/         # save_pretrained() – fast tokenizer + tokenizer config
  head.pt            # P2 ContextualNERModel head, torch weights_only=True
  config.json        # training/config provenance
```

Adapter kiểm: đủ các file, `mode=softmax` (CRF gate chưa mở), danh sách `labels` trùng **đúng thứ tự 43 BIO tags**, `tokenizer.is_fast`, positional cap và state_dict strict. Chỉ đọc file checkpoint cục bộ (không tải model từ Internet). Tránh mở checkpoint không rõ nguồn. **Model weight, revision, provenance phải do P2 cung cấp, không có trong ZIP này.**

Thử sau khi đã bàn giao checkpoint:

```bash
pip install -r requirements-transformer.txt
python -m tier2_unified predict --backend transformer-e0 \
  --checkpoint-dir /PATH/TO/P2_CHECKPOINT --input examples/input_sentences.jsonl \
  --output artifacts/p2_e0_new.jsonl --max-length 512 --overlap-tokens 128
```

Kết quả adapter chỉ là nghiên cứu và **không tự chứng nhận parity với G3 output P2**. Cần đối chiếu raw logits/tag/offset với output P2 cùng checkpoint và release trước khi đưa vào evaluation chính thức. CRF bị từ chối theo chính sách NOT_OPEN.
