# Hướng dẫn ngắn cho Windows

Mở PowerShell tại thư mục giải nén. Cài Python 3.11+ và spaCy 3.8.x:

```powershell
python -m pip install -r requirements.txt
python -m tier2_unified status
python -m tier2_unified predict --backend spacy --seed 1 --input examples/input_sentences.jsonl --output artifacts/example_new.jsonl
python -m tier2_unified validate --input artifacts/example_new.jsonl --predictions
python -m pytest -q tests
```

Muốn đánh giá trên Dev: dùng `data/dev.jsonl` làm input và `evaluate --gold data/dev.jsonl`; đây là Dev dùng chọn model-best, không phải test độc lập. Mỗi lần chạy dùng tên file output mới để tránh ghi đè.

Checkpoint Transformer E0 của Người 2 **chưa có trong release**: lệnh dùng nhánh P2 sẽ thất bại có chủ đích cho tới khi bàn giao checkpoint hợp lệ và khóa G3. Không dùng bản này sửa `model_ner/model-best` trong production.
