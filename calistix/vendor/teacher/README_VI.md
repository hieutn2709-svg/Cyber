# CaliSTIX – Bản bàn giao để giảng viên đọc code và chạy thử

**Trạng thái:** RESEARCH DEMO ONLY – G3 NO-GO. Đây là bộ điều phối và hướng dẫn, chưa chứa hai ZIP gốc. Không phải sản phẩm đã nghiệm thu. Không có CRF đã huấn luyện; P2 RoBERTa pilot 250/3526 bước, Micro-F1 dev 13,10%; P1 spaCy seed 1 nằm trong ZIP P3. Không có kết quả F1 ensemble. Không thay thế mô hình thật bằng model tải từ mạng.

## A. Người bàn giao (nhóm sinh viên)
1. Giải nén bộ kit. Chép chính xác hai file sau vào `CALISTIX_TEACHER/originals/`:
   - `P2_TRANSFORMER_NER_PILOT_PARTIAL_FOR_REVIEW.zip`
   - `P3_DECODING_ENSEMBLE_INTEGRATION_READY.zip`
2. Nên bổ sung `P1_SPACY_NER_INTEGRATION_PARTIAL_20261125.zip` nếu muốn thầy xem thêm nguồn P1; chưa có SHA đối chiếu độc lập, không thay checkpoint trong P3.
3. Thực hiện chạy kiểm thử trên máy nhóm theo mục B trước khi gửi. Lưu lại kết quả, đặc biệt RUN_RECEIPT.json và trạng thái các phương thức fusion. Kiểm tra quyền chia sẻ bộ dữ liệu train/dev trong ZIP gốc trước khi chuyển giao.
4. Từ thư mục CALISTIX_TEACHER, chạy `python make_handover.py` để tạo `CALISTIX_TEACHER_FULL.zip` ở thư mục cha. Script chỉ kiểm SHA/CRC của ZIP, không chứng nhận inference. Nếu file đích đã tồn tại, đổi tên file cũ trước khi chạy lại. Gửi file FULL sau khi đã chạy thực tế thành công và báo cáo đúng phạm vi. Không gửi kit chưa có mô hình như một sản phẩm hoàn chỉnh.

## B. Giảng viên (Windows PowerShell, CPU được hỗ trợ về thiết kế)
Giải nén ZIP, mở terminal tại thư mục `CALISTIX_TEACHER`. Cần Python 64-bit 3.11 hoặc 3.12 (đề xuất, chưa xác nhận trên máy đích), đủ dung lượng đĩa để giải nén, RAM phù hợp, Internet khi cài thư viện. Không cần Drive, GPU hay API key. Sau khi cài, inference dùng tài sản local. Không có wheelhouse offline.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe run_demo.py --prepare-only
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_demo.py --input "C:\du_lieu\bao_cao_cti.docx"
```
Thay đường dẫn input bằng file thật trên máy. Dùng `.txt` UTF-8, `.docx`, `.pdf` có lớp text (PDF scan và .doc cũ chưa hỗ trợ). Trên Linux/macOS dùng `.venv/bin/python` thay `.venv\Scripts\python.exe`.

`--prepare-only` kiểm SHA ZIP và trọng số P2, giải nén vào `review_...`, in đường dẫn P2/P3 để xem code. Không cần cài ML cho bước này. Khi chạy inference, script tạo thư mục review mới, chạy verify.py và pytest gốc P3, nạp checkpoint, kiểm thứ tự BIO và fingerprint tokenizer. Nếu bất kỳ gate nào lỗi thì dừng. Không bỏ qua kiểm SHA hoặc fingerprint. Python 3.13.5 và spaCy 3.8.11 từng được ghi nhận ở môi trường kiểm tra hiện có; checkpoint spaCy huấn luyện bằng 3.8.16 có thể cảnh báo W095. Phiên bản torch/safetensors/pytest chưa khóa đầy đủ. Cấu hình Windows và tương thích thư viện còn cần kiểm thử thực tế.

## C. Kết quả
Mở thư mục `review_.../output/`:
- `RESULTS.json`: raw text, dự đoán từng mô hình, fusion, conflict và provenance.
- `ENTITIES_UNION.csv`: danh sách thực thể, offset, nhãn, nguồn, vote count.
- `RUN_RECEIPT.json`: thông tin môi trường và trạng thái lần chạy thật.
- `CALISTIX_DEMO_RESULTS.zip` nằm cạnh thư mục output.

Single, Union, Comparison và Conflict Reporting là các chế độ demo. Majority phải BLOCKED vì chỉ có hai họ mô hình. Không tính F1 từ văn bản không có Gold. Offset tính trên văn bản trích xuất. P2 chia đoạn không chồng lấn theo giới hạn 256 token (chính sách demo, không phải E0 512/128); có thể mất ngữ cảnh ở biên. Xem `HUONG_DAN_DOC_CODE.md` để đọc theo thứ tự.

## D. Phạm vi kiểm thử bộ kit
Kiểm tra cú pháp script, CLI help, đọc DOCX/PDF thực từ báo cáo sẵn có, và xác nhận từ chối chạy khi thiếu ZIP. Không nạp checkpoint thật hoặc chạy end-to-end tại phiên tạo kit: quyền sao chép ZIP nguồn vào Python bị từ chối. Hãy chạy trên máy nhóm trước khi gửi cho giảng viên.
