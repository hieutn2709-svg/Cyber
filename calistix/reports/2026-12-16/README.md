# CaliSTIX: đối chiếu trước E0, ngày 16/12/2026

**G3: NO_GO. E0: chưa chạy.** Bản này cập nhật [kiểm kê ban đầu](../2026-12-13/G3_REVIEW_VI.md). Đã tìm lại thư mục bàn giao ngày 17/11/2026 và chạy lại trên CPU phần kiểm tra bộ tách token. Kết quả G0 dưới đây lấy từ biên bản GPU cũ, không phải lượt GPU mới. Thực nghiệm pilot ngày 13/12 vẫn giữ nguyên. Xem [bản thảo tiếng Anh](../../paper/context_coverage_results.md).

## 1. Các phép kiểm tra đã thực hiện

- **G0.** Đủ ba biên bản Tesla T4, FP32, 512 token. Mỗi biên bản ghi một bước tối ưu và sai khác logit tối đa bằng 0 khi nạp lại. Đã đối chiếu phiên bản, SHA-256 tệp cấu hình, tokenizer và hàm băm trọng số do Drive trả về với manifest. Không dùng trọng số thử G0 để chấm điểm. Khi đổi bản phát hành cần kiểm tra tương thích môi trường.
- **G1.** [Bảng độ bao phủ](coverage.csv) đối chiếu 37.513 trường hợp theo bảy cấu hình với dữ liệu gốc. Mỗi thực thể được tính một lần mỗi cấu hình. Nhóm đặc điểm có thể trùng nhau; dùng cờ đặc điểm từ bản lưu. Các cột đo độ bao phủ và biên, không đo F1.

| Bộ tách token | Độ dài | Đủ trong cửa sổ đầu | Đúng hai biên khi trượt |
|---|---:|---:|---:|
| RoBERTa | 256 | 2.897 | 5.359 |
| RoBERTa | 512 | 3.280 | 5.359 |
| BERT | 256 | 2.868 | 5.356 |
| BERT | 512 | 3.232 | 5.356 |
| SecureBERT | 256 | 2.892 | 5.359 |
| SecureBERT | 512 | 3.266 | 5.359 |
| SecureBERT, kiểm tra riêng | 1.024 | 3.824 | 5.359 |

- **G2.** [Cùng 120 thực thể](review120.csv), 84 dòng dev, 21 nhãn cho mỗi bộ tách token. Kiểm tra tự động 440 cửa sổ lưu trữ với 117.981 vị trí token, bao gồm token đặc biệt. Đã xác nhận 21 tệp theo danh mục SHA-256 của ba bộ. Những mẫu này đạt 120/120 nhưng không có trường hợp nào trong [16 lỗi cũ tính theo cặp bộ tách và thực thể](historical_failures.csv). Đây không phải xác nhận thủ công của người thứ ba.
- **Toàn bộ G2.** Chạy lại 34.271 thực thể mỗi bộ. Phiên bản ứng viên sửa được hai lỗi RoBERTa và một lỗi SecureBERT. BERT gốc vẫn lỗi 13, ánh xạ thăm dò sửa được 13 nhưng chưa được chấp thuận. Không sửa nhãn. [Biên bản đầy đủ](audit.json).
- **SecureBERT.** Tái tạo riêng quy tắc cũ cho token toàn khoảng trắng bằng cách đưa biên trái tới biên phải. Đối chiếu khớp vết lưu của mẫu và ca lỗi. Cách giữ nguyên token toàn khoảng trắng thay đổi 39 vị trí và nhãn BIO trên train/dev (11 trong mẫu). Cả hai cách đều khôi phục đủ nhãn nếu dùng bộ giải mã hiện tại. Cần duyệt quy tắc trước khi huấn luyện vì mặt nạ mất mát khác nhau.
- **52 và 8 cảnh báo.** Chạy cùng bộ phát hiện trên biên thô cho 6 RoBERTa + 46 SecureBERT (41 train, 5 dev). Trên biên đã xử lý còn 6 + 2. Tất cả [8 sự kiện hiện tại](offset_events.json) đều ở ba dòng train chỉ có một cửa sổ. Chúng liên quan các token khác vị trí thứ tự, không phải ghép hai cửa sổ. Bốn sự kiện chạm một nhãn file chung tại APTNER:7295. Tái tạo được số lượng, chưa chứng minh từng sự kiện trùng với danh mục 52 gốc khi chưa có danh mục chi tiết.

## 2. Độ nhạy của kết quả và tập kiểm thử dự kiến

[39 phép chấm lại](sensitivity.csv) giữ nguyên checkpoint và dự đoán. Loại cả 30 dòng chứa dòng train dài ít nhất 80 ký tự thì còn 1.355 dòng, duy nhất một dòng dài, và hai cách cùng đạt 57,47%. Nếu chỉ bỏ các nhãn và dự đoán nằm trọn trong một đoạn trùng, điểm tăng từ 51,30% lên 57,56%. Đây là phân tích sau khi nhìn kết quả, không ước lượng tác động nhân quả. [Đối chiếu nhãn](label_agreement.json): 287/2.203 thực thể cùng biên khác loại, 221 trường hợp tool (train) và malware (dev). Ưu tiên kiểm lại quy ước, không đổi nhãn tự động.

Đã sàng lọc [34 văn bản](external_inputs.json) thuộc thư mục AnnoCTR/text/test ở một phiên bản cố định. Nguồn: Lange et al. (2024), [AnnoCTR](https://aclanthology.org/2024.lrec-main.103/), [kho dữ liệu](https://github.com/boschresearch/anno-ctr-lrec-coling-2024/tree/d510b6949e1938d47c93a43eedd562dc538439dc), CC BY-SA 4.0. Chỉ sử dụng văn bản, không lấy nhãn hay chấm dự đoán. [Kết quả](external_screen.csv): không có chuỗi trùng 80 ký tự hoặc 10/20 đơn vị chữ số và chữ cái liên tiếp sau NFKC, casefold và tách dấu câu với một dòng train/dev. Không dò qua biên dòng. [14 cặp](external_pairs.json) có phần chung nội bộ, tạm gom 25 thành phần bằng liên kết từ 10 đơn vị. Chưa khẳng định độc lập, chưa đối chiếu tập nhãn.

## 3. Việc chờ nhóm quyết định

[Dự thảo cho nhóm](protocol_review.md) ghi cụ thể tám nhãn đề xuất, các lựa chọn cần duyệt và nguyên tắc đánh giá. Không dùng phiếu tự động thay cho ba xác nhận cá nhân được yêu cầu trong mẫu của gói bàn giao.

## 4. Reproduction

The [CPU notebook](../../CaliSTIX_G0_G2_Replay_CPU.ipynb) expects the private `CaliSTIX_Replay_16122026.zip` bundle (SHA-256 `ac12e510bf8e0460edfa78f58596617051cfdf33e044fc09f20323d47c8a1ac0`). Its computation was replayed on a local CPU from a clean extraction. All nine output files matched the reference checksums. These are verification files, not E0 runs. Four separate, unsigned review forms cover the sample, historical failures, conflicting labels and potential external reports.

Python 3.12, tokenizers 0.22.1, NumPy. Use the private, hash-checked reproduction bundle. Its archive/ contains g0r, g0b, g0s (GPU receipts and revision manifests), ckr, ckb, cks (configuration and tokenizer only), drive_weights.json (Drive SHA-256 metadata), g1 (original tables), g2r, g2b, g2s (all seven artifacts plus checksums per encoder), target (failure traces), hist/handover_audit.json, export (pilot manifest, identity, metrics and predictions), and trace.jsonl (paired predictions). kit/ holds the frozen train/dev, labels and evaluator. outside/ contains only the upstream plain-text test inputs in their original paths. For each replay use a new output directory. No checkpoint weights, E0 runner, external gold labels or signed approvals are in the bundle.

```bash
python -B calistix/scripts/reconcile_backup.py --kit kit --archive archive --out run
python -B calistix/scripts/paired_sensitivity.py --kit kit --archive archive --out run
python -B calistix/scripts/screen_reports.py --kit kit --tokenizer archive/ckr/tokenizer.json --src outside --lock calistix/reports/2026-12-16/external_inputs.json --out run
python -B calistix/scripts/review_packet.py --kit kit --results run --dest private_review
```

The first script validates archived G0 and replays coverage, candidate BIO offsets and the BERT shadow rule. It uses the archived feature assignments, not inferred features. The second checks predictions against the paired dev audit and runs post hoc sensitivity checks. The third never reads external annotations. The fourth creates unsigned review queues; store them outside Git.
