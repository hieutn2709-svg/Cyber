# G2R 18/11: trạng thái liên quan hợp nhất mô hình

Theo gói review độc lập Người 3 ngày 18/11 và hồ sơ Người 1:

- 13 ca BERT U+0008/U+200D: kiểm raw text/offset trên dữ liệu được trích; chưa có bằng chứng khép lại căn nguyên cuối.
- 52 sự kiện offset trong new replay: khác 8 sự kiện gốc; còn chờ đối chiếu sự kiện gốc, patch và release đầy đủ.
- G2R diagnostic SecureBERT báo cáo hồi quy lớn; chưa được coi patch/encoder đã nghiệm thu.
- Bằng chứng P2 full manifest còn thiếu nhiều file trong gói trích; memo Người 3 đề nghị **REQUEST_CHANGES**, G3 **NO-GO**.
- GOLD alignment không chứng minh CRF Viterbi; `same-window`, `cross-window`, `owner-window`, fragment mask và aggregation phải được kiểm trên raw trace đúng release.
- Raw E0 512/128 inference **không phải điều kiện vòng để mở chính G3/E0**; chỉ kiểm sau khi được phép chạy.

Bằng chứng đính kèm: `evidence/person3/g2r_20261118/`; có cả code kiểm toán độc lập và bảng dữ liệu (không sửa nguồn). Không suy ra từ đó checkpoint P2 đã tồn tại hoặc đủ quyền tích hợp.
