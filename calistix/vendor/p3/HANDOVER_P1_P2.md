# Bàn giao 25/11/2026

**Người 1:** nhận ZIP này, chạy `python verify.py`, `python -m pytest -q`, sau đó demo spaCy thực và fusion từ các prediction envelopes. Dùng seed 1 cố định cho demo; không chọn seed theo testcase. G3 vẫn NO-GO. Không coi fixture Majority là kết quả mô hình thật. Nếu Người 2 chưa có checkpoint/prediction research hợp lệ, demo một nguồn và hiển thị missing.

**Người 2:** nhận cùng ZIP (chung API). Bàn giao prediction envelopes của Transformer từ checkpoint research thực đã được phép sử dụng, hoặc windows/reference/emissions với tokenizer fingerprint, encoder revision, BIO ordering, checkpoint SHA và receipt. Nếu chưa có checkpoint, báo NOT_AVAILABLE. Không huấn luyện E0 khi G3 chưa mở; không chuyển trainer B thành production. Nếu có CRF thực, gửi trained transitions, start/end weights, emission head/encoder binding và kết quả thực để kiểm toán adapter riêng. Không dùng cùng encoder Softmax/CRF như hai phiếu độc lập.

**Người 3:** giữ bản SHA và source provenance; fusion không sửa Gold, evaluator hay production. Không ghi xác suất correctness từ vote_count.
