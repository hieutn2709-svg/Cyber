# Kết quả kiểm chứng CaliSTIX

Thực nghiệm CPU được thực hiện ngày 08/12/2026; hồ sơ GitHub hoàn thiện ngày 09/12/2026. Đã nạp lại checkpoint và chạy suy luận toàn bộ tập dev, không chỉ chép các số liệu lịch sử. Chưa huấn luyện thêm vì môi trường không có GPU.

## Kết quả đo trên 1385 câu và 5359 thực thể chuẩn

| Cấu hình | Precision | Recall | Micro F1 | Macro F1 |
|---|---:|---:|---:|---:|
| spaCy seed 1 | 67,55 | 60,68 | 63,93 | 39,56 |
| spaCy seed 42 | 66,51 | 62,10 | 64,23 | 37,69 |
| spaCy seed 2026 | 66,49 | 62,25 | 64,30 | 39,63 |
| RoBERTa pilot bước 250 | 21,51 | 9,42 | 13,10 | 4,18 |
| Union spaCy seed 1 và RoBERTa pilot | 50,30 | 62,72 | 55,83 | 35,82 |

Đơn vị các chỉ số là phần trăm. Union tăng 109 thực thể đúng nhưng thêm 1759 thực thể sai so với spaCy seed 1, khiến F1 giảm 8,10 điểm phần trăm. Đây là căn cứ để chưa chọn union hiện tại làm cấu hình cải tiến. Kết quả không chứng minh spaCy tốt hơn một RoBERTa đã huấn luyện đầy đủ: checkpoint RoBERTa mới ở bước 250/3526, giới hạn 256 token và khác chế độ ngữ cảnh của spaCy.

Ba tệp dự đoán spaCy khớp byte với bản bàn giao. Toàn bộ 1385 hàng gold và dự đoán RoBERTa cũng khớp sau khi đọc JSON. Thời gian tổng chạy suy luận được ghi nhận khoảng 144,7 giây; đây là thời gian của môi trường CPU hiện tại, không phải cam kết tốc độ triển khai.

## Kiểm tra đã hoàn thành

- Kiểm SHA ba đầu vào, hai ZIP mô hình nhúng, các tệp đóng băng của pilot và 62 tệp trong manifest P3.
- Kiểm thử gốc P3: 40 đạt; unified: 26 đạt; pilot: 9 đạt. Bộ kiểm tra bổ sung cho ghép dữ liệu và provenance: 11 đạt.
- Chạy demo bàn giao bằng checkpoint thật: union tạo 7 thực thể trên văn bản smoke đi kèm; majority bị chặn đúng vì chỉ có hai họ mô hình. Không tính F1 trên văn bản không có gold.
- 14103 câu train và 1385 câu dev không trùng nguyên văn hoặc sau chuẩn hóa hoa thường/khoảng trắng. Chưa đánh giá near-duplicate và không có mã tài liệu gốc để kết luận độc lập cấp báo cáo.
- Giữ nguyên mẫu số 5359 thực thể khi chấm, kể cả thực thể bị cắt bởi giới hạn token.
- Đã kiểm tra chéo mã nguồn mới, sửa cách định danh checkpoint để không nhầm hash dự đoán với hash mô hình, kiểm seed và chính sách cửa sổ của spaCy.

spaCy runtime 3.8.11 thấp hơn dải >=3.8.16 trong metadata checkpoint. Dải này được ghi rõ; runtime dùng để tái lập bản bàn giao và đã khớp dự đoán ở cả ba seed. Các log còn có cảnh báo plugin pytest, không có kiểm thử thất bại.

## Phần chưa chạy và lý do

Lệnh train_pilot.py dừng ở kiểm tra CUDA với thông báo cần T4. Không có bước optimizer mới, chưa có checkpoint hoàn tất 3526 bước, chưa có E0 512/128, chưa có kết quả CRF. Đây là giới hạn tài nguyên hiện tại; không thay đổi cổng kiểm tra để chạy một giao thức khác.

Bộ dữ liệu hiện có chỉ đủ chấm thực thể mức câu. Dev đã dùng chọn model-best của spaCy. Chưa có holdout độc lập, nhãn quan hệ và thực nghiệm calibration; chưa thể kết luận đóng góp chính của CaliSTIX-Doc hoặc chuẩn bị một bài báo hoàn chỉnh để nộp.

## Việc tiếp theo

1. Hoàn tất pilot RoBERTa bằng notebook P2_GPU_RUN_ALL.ipynb trên T4. Notebook tải gói train từ GitHub, kiểm SHA và lưu checkpoint trực tiếp vào Drive. Đây là lần chạy mới; chỉ dùng RESUME=True khi tiếp tục đúng run đã tạo bởi notebook.
2. Sau khi nhận STATUS.json và ZIP kết quả, tái lập dev, kiểm coverage và so sánh lại union; không dùng synthetic50 để chọn mô hình.
3. Theo protocol bàn giao, E0 chính thức cần chốt điều kiện 512/128, ba seed 1/42/2026, tiêu chí lớp trọng yếu và kiểm alignment trước khi triển khai. Các thử nghiệm này không được gắn nhãn đã hoàn thành từ pilot 256 token.
4. Chuẩn bị dữ liệu CTI có mã tài liệu thật, nhãn quan hệ và tập kiểm thử độc lập. Tách dữ liệu chọn mô hình và dữ liệu hiệu chỉnh xác suất.
5. Thực hiện đối chứng có/không calibration và có/không ràng buộc STIX, báo cáo cả độ chính xác trích xuất và lượng thông tin bị loại khi xuất STIX.

Bản working_results.md đã ghi phần phương pháp và kết quả đủ bằng chứng để tái sử dụng khi viết bài; các kết quả còn thiếu được nêu là công việc tiếp theo.
