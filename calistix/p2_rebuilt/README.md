# CaliSTIX P2-R1 | Bản dựng lại để thẩm định

Không phải mã phát hành P2 gốc, không kế thừa phê duyệt, không dùng AI thay người ký. Nguồn đối chiếu: transformer_protocol.json (v1.1, còn là dự thảo), ba bộ tokenizer và hồ sơ 17/11, mã xử lý cửa sổ 13–17/12, evaluator và dữ liệu có SHA-256 từ kit pilot. Mã dùng lại lấy từ nhánh calistix-research-20261209 tại 9479abee60c1c4e496047a9e1a4f4e204784014e. Ma trận so với reports/2026-12-17/summary/e0_plan_only.csv bỏ duy nhất cột trạng thái. Bộ kiểm tra G3 này chỉ có giá trị cho R1 nếu nhóm chấp nhận thay phiên bản cũ.

## Chạy an toàn

Dùng gói ZIP riêng trên Drive đã kiểm SHA, giữ nguyên cấu trúc sau khi giải nén. Hoặc clone nhánh và đặt P2_INPUTS trỏ tới thư mục chứa kit/ và archive/ từ CaliSTIX_Replay_16122026.zip. Kho mã không chứa dữ liệu, mô hình, phiếu đã ký hay dự đoán riêng. Python 3.11+, tokenizers 0.22.1 và numpy cho CPU. Từ calistix/p2_rebuilt:

    export P2_WORK=/duong/dan/rieng/P2_R1
    python scripts/verify_gate.py --phase INIT
    python scripts/smoke_cpu.py
    python scripts/audit.py
    python scripts/verify_gate.py --phase G3

INIT kiểm manifest và tạo hai mẫu PENDING trong P2_WORK/governance, không ghi đè. Nếu chưa duyệt, G3 trả mã 2 và ghi G3_status.json. CPU chỉ kiểm đường đi bằng softmax NumPy nhỏ cùng bộ chấm thật; diagnostic/ không được làm bằng chứng G3. Mỗi lần chạy lại diagnostic dùng P2_WORK riêng. Đóng gói lại bằng python scripts/package.py với bộ đầu vào riêng đã đối chiếu. Không tự tái tạo manifest khi tệp sai SHA.

## Quyết định cần xác nhận

- Giữ Gold, 21 loại, 43 thẻ BIO, nhãn AI nghiên cứu nằm ngoài huấn luyện. Khóa đánh giá source:sent_id chỉ ở mức câu. Không tuyên bố holdout độc lập.
- RoBERTa dùng offset gốc; BERT mở rộng biên ở U+0008/U+200D theo bert_shadow, một giả thuyết hậu kiểm trên 13 lỗi; SecureBERT trim và bỏ giám sát token chỉ là khoảng trắng (39 vị trí thay đổi). Không sửa văn bản. Chấp nhận các lựa chọn này là một phần của duyệt thay thế.
- 512 gồm hai token đặc biệt; chồng 128, bước 382. Học tại cửa sổ khớp sớm nhất, che -100 ở các cửa sổ khác. Dự đoán chọn token xa mép nhất, hòa chọn cửa sổ sớm hơn, ghép theo chỉ số token rồi mới giải mã. Không dùng biên Gold để dự đoán. Trace ghi [chỉ số, id, đầu gốc, cuối gốc, đầu hiệu lực, cuối hiệu lực, id nhãn].
- Cấu hình E0 theo CSV. Lựa chọn mới: AutoModelForTokenClassification, eager attention, AdamW cho toàn bộ tham số, warmup tuyến tính 10%, giảm tuyến tính, clip 1, không dùng TF32. Chọn micro-F1 dev chính xác theo bộ chấm chuẩn (hai chữ số), hòa chọn epoch sớm nhất, dừng sau ba epoch không cải thiện. Báo mean và SD mẫu từng mô hình. Kiểm tra độ dài 1024 chỉ thuộc G1. Không mở CRF, dò LR hoặc chấm holdout.

## Bằng chứng chính thức của R1

1. Ba người thật xem giao thức, manifest, nhánh thay thế và tám nhãn đề xuất trước E0. Điền name và timestamp ISO 8601 có múi giờ theo đúng vai trò trên từng mẫu. Chỉ sau quyết định thực đặt TEAM_PROTOCOL_LOCK_v1.1.json thành SIGNED, adopt_replacement thành true, và key_labels_approval_v1.1.json thành APPROVED. Nếu đổi nhãn hoặc chính sách, cần bản mới và thẩm định lại.
2. Dùng một GPU CUDA, PyTorch tương thích và pip install -r requirements.txt. Chạy python scripts/run_g0.py để tải trọng số safetensors theo revision, thử một bước FP32 từng encoder và nạp lại. Không đánh giá dev trong G0. Sau đó python scripts/audit.py --formal tạo results/g1_coverage và results/g2_alignment. Nếu gián đoạn không ghi đè thư mục dở; giữ để đối chiếu, dùng thư mục làm việc mới. Người 1 kiểm SHA, Người 3 kiểm trace và schema.
3. Chỉ khi đủ bằng chứng: python scripts/prepare_gate_approval.py tạo results/gate_approval.json ở PENDING. Cả ba người xét duyệt và tự điền xác nhận có múi giờ, accept_g2=true và status=GO nếu đồng ý. Đây là xác nhận khai báo, không phải chữ ký số; kiểm tra thủ công danh tính, lịch sử tệp và quyền Drive. Không sửa dữ liệu/bằng chứng sau khi ký.
4. Chạy python scripts/verify_gate.py --phase G3. Chỉ sau PASS và quyết định chạy thật dùng ALLOW_G3=YES bash scripts/run_e0_9runs.sh hoặc ALLOW_G3=YES python scripts/train_e0.py --run E0_roberta_S1. Chạy lần lượt, một runtime, đủ chỗ trống (nên dự trù 15 GB trên Drive). Tệp ACTIVE.json là chốt chống chạy trùng, không phải khóa phân tán. Nếu phiên dừng bất thường phải xác minh mọi runtime đã dừng, giữ bản sao chốt cũ ngoài thư mục rồi mới bỏ chốt. Chỉ đặt RESUME=YES khi có latest.json và đúng checkpoint; mã kiểm lại SHA, trạng thái, cấu hình, phê duyệt và môi trường. Không nạp checkpoint từ nguồn lạ. Chỉ nạp trạng thái tin cậy với weights_only. Lưu mỗi 500 bước và cuối epoch; khi hoàn tất giữ trọng số tốt nhất, lịch sử, dự đoán dev và run_summary.json, loại trạng thái optimizer. Xem results/e0/summary.json khi đủ 9. Không chạy đè kết quả hoặc dùng kết quả pilot như E0.
