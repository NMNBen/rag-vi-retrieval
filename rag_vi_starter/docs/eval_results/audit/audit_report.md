# Kiểm tra nhãn: A1 (tự động) so với LLM (LLM)

- LLM = mô hình ngôn ngữ lớn (Claude, LLM-as-a-judge) — KHÔNG phải người chấm; chấm theo cùng tiêu chí 0/1/2 trong docs/annotation_guide.md
- Mẫu: 60/60 câu test đã chấm đủ (653 cặp); chọn ngẫu nhiên 15 câu/lĩnh vực, seed=42
- Ứng viên mỗi câu = hợp top-5 của 5 retriever ∪ passage có nhãn A1 > 0; LLM chấm mù (không thấy nhãn A1, passage gốc, hay hệ thống nào trả về)
- A1: passage gốc = 2, passage kề (±1) = 1, còn lại = 0 (ứng viên ngoài pool A1 coi là 0)

## 1. Độ đồng thuận

| Chỉ số | Giá trị |
|---|---|
| Số cặp | 653 |
| Khớp hoàn toàn (0/1/2) | 74.3% |
| Khớp liên quan / không liên quan | 82.5% |
| Cohen's kappa 3 mức | 0.40 |
| Cohen's kappa liên quan/không | 0.56 |

Ma trận nhầm lẫn (hàng: A1, cột: LLM):

| A1 \ LLM | 0 | 1 | 2 |
|---|---|---|---|
| **0** | 421 | 39 | 16 |
| **1** | 58 | 25 | 34 |
| **2** | 1 | 20 | 39 |

## 2. Phân loại bất đồng

- Passage gốc bị LLM chấm 0 (câu hỏi lệch đề / passage không trả lời được): **1** / 60; chấm 1 (chỉ trả lời một phần): 20
- Passage kề bị LLM chấm 0 (nhãn "kề = 1" quá rộng): **58** / 117
- Passage liên quan bị nhãn A1 bỏ sót (A1 = 0, LLM > 0): **55** cặp (16 trong số đó LLM chấm 2), ở 30/60 câu hỏi
- Passage bị bỏ sót do retriever nào đưa vào top-5: Hybrid-RRF 40, Adaptive Hybrid 37, BM25-noaccent 36, Dense (e5 v2) 35, BM25 (âm tiết) 33

## 3. Các retriever theo nhãn A1 và nhãn LLM (cùng 60 câu, @5)

| Retriever | NDCG@5 (A1) | NDCG@5 (LLM) | MRR@5 (A1) | MRR@5 (LLM) | Recall@5 (A1) | Recall@5 (LLM) |
|---|---|---|---|---|---|---|
| BM25 (âm tiết) | 0.556 | 0.703 | 0.736 | 0.811 | 0.883 | 0.917 |
| BM25-noaccent | 0.524 | 0.669 | 0.724 | 0.797 | 0.783 | 0.883 |
| Dense (e5 v2) | 0.613 | 0.668 | 0.771 | 0.820 | 0.900 | 0.917 |
| Hybrid-RRF | 0.648 | 0.784 | 0.832 | 0.886 | 0.933 | 0.967 |
| Adaptive Hybrid | 0.683 | 0.784 | 0.867 | 0.914 | 0.950 | 0.967 |

Thứ tự theo NDCG@5 — A1: Adaptive Hybrid > Hybrid-RRF > Dense (e5 v2) > BM25 (âm tiết) > BM25-noaccent

Thứ tự theo NDCG@5 — LLM: Hybrid-RRF > Adaptive Hybrid > BM25 (âm tiết) > BM25-noaccent > Dense (e5 v2)

Hiệu NDCG@5 theo nhãn LLM (Adaptive Hybrid − phương pháp khác), KTC 95% bootstrap:

- so với BM25 (âm tiết): +0.081 [+0.008, +0.153]
- so với Dense (e5 v2): +0.115 [+0.059, +0.179]
- so với Hybrid-RRF: -0.001 [-0.039, +0.037]

Lưu ý: mẫu nhỏ (60 câu) nên khoảng tin cậy rộng; kết quả chính vẫn là tập test 696 câu với nhãn A1, phần này dùng để ước lượng độ tin cậy của nhãn A1.

## 4. Ca điển hình cho phân tích lỗi (Adaptive Hybrid, nhãn LLM)

Ký hiệu: ✓✓ = LLM chấm 2, ✓ = LLM chấm 1, ✗ = LLM chấm 0; [A1: gốc/kề] = nhãn tự động.

### 4.1 Thành công: Adaptive Hybrid đúng ở hạng 1 trong khi BM25 hoặc Dense trượt top-5 (3 câu)

**Q0016** (Giáo dục, Thuật ngữ): _student-centered learning nhằm mục đích gì?_

- BM25 (âm tiết): (1) ✓✓ Phương pháp giáo dục [A1: gốc]; (2) ✗ Phần mềm giáo dục; (3) ✗ Chương trình đánh giá học sinh quốc tế; (4) ✗ Chương trình đánh giá học sinh quốc tế; (5) ✗ Vật lý học
- Dense (e5 v2): (1) ✗ Giáo dục; (2) ✗ Học; (3) ✗ Tâm lý học giáo dục; (4) ✗ Giáo dục; (5) ✗ Tâm lý học giáo dục
- Adaptive Hybrid: (1) ✓✓ Phương pháp giáo dục [A1: gốc]; (2) ✗ Giáo dục; (3) ✗ Học; (4) ✗ Tâm lý học giáo dục; (5) ✗ Giáo dục
- Ghi chú của LLM (Phương pháp giáo dục): Nêu rõ mục đích: phát triển tính tự chủ và độc lập của người học

**Q0027** (CNTT, Không dấu): _nhuoc diem cua chuyen mach goi la gi_

- BM25 (âm tiết): (1) ✗ Nhà Lý; (2) ✗ Tiến hóa; (3) ✗ Nhà Lý; (4) ✗ Quang học; (5) ✗ Hà Nội
- Dense (e5 v2): (1) ✗ Núi lửa; (2) ✗ Núi lửa; (3) ✗ Huế; (4) ✗ Nhà Lý; (5) ✗ Vi khuẩn
- Adaptive Hybrid: (1) ✓✓ Mạng máy tính [A1: gốc]; (2) ✗ Mạng máy tính; (3) ✗ Mạng máy tính; (4) ✗ Mạng máy tính; (5) ✗ Mạng máy tính [A1: kề]
- Ghi chú của LLM (Mạng máy tính): Nêu nhược điểm chuyển mạch gói: tập hợp gói tin tại nơi nhận, xử lý mất gói
- Ghi chú của LLM (Mạng máy tính): Còn nội dung nhược điểm nhưng đầu câu bị cắt, không rõ là của chuyển mạch gói

**Q0446** (Bách khoa, Không dấu): _an toan khi dong dat trong toa nha cao tang can tranh dung thang may vi sao_

- BM25 (âm tiết): (1) ✗ Luật Phòng, chống ma túy — Chương II. TRÁCH NHIỆM PHÒNG, CHỐNG MA TÚY | Điều 11. Cơ quan chuyên t; (2) ✗ Việt Nam; (3) ✗ Việt Nam; (4) ✗ Việt Nam; (5) ✗ Trắc nghiệm khách quan
- Dense (e5 v2): (1) ✗ Ngôn ngữ định nghĩa dữ liệu; (2) ✗ Làm việc với View ( khung nhìn ); (3) ✗ Ngôn ngữ định nghĩa dữ liệu; (4) ✗ Làm việc với View ( khung nhìn ); (5) ✗ Làm việc với View ( khung nhìn )
- Adaptive Hybrid: (1) ✓ Động đất [A1: gốc]; (2) ✓✓ Động đất [A1: kề]; (3) ✗ Động đất; (4) ✗ Động đất; (5) ✗ Hiệu ứng nhà kính
- Ghi chú của LLM (Động đất): Không dùng thang máy vì động đất kèm mất điện, bị kẹt
- Ghi chú của LLM (Động đất): Lý do bị cắt: mất điện, dùng thang máy sẽ bị kẹt

### 4.2 Thất bại: không có passage liên quan nào trong top-5 của Adaptive Hybrid (2 câu)

**Q0365** (Giáo dục, Từ khóa): _truong dai hoc noi tieng the ky 13 thuoc nhung vien dai hoc lon nao o Chau Au_

- BM25 (âm tiết): (1) ✗ Giáo dục trung học; (2) ✗ Thử nghiệm phần mềm; (3) ✗ Thủ tục lưu trữ; (4) ✗ Lev Vygotsky; (5) ✗ Mặt Trời
- Dense (e5 v2): (1) ✗ Luật Bảo vệ quyền lợi người tiêu dùng — Chương I. NHỮNG QUY ĐỊNH CHUNG | Điều 13. Ngày Quyền của người tiêu dù; (2) ✗ Luật Điện ảnh — Phần kết; (3) ✗ Nhà Lý; (4) ✗ Luật Viễn thông — Phần kết; (5) ✗ Nhà Lý
- Adaptive Hybrid: (1) ✗ Giáo dục bậc cao; (2) ✗ Thạc sĩ; (3) ✗ Giáo dục; (4) ✗ Trường đại học; (5) ✗ Trường đại học
- Ghi chú của LLM (Trường đại học): Sorbonne-Paris, Merton-Oxford, Peterhouse-Cambridge thế kỷ 13
- Ghi chú của LLM (Trường đại học): Sorbonne-Paris, Merton-Oxford, Peterhouse-Cambridge thế kỷ 13

**Q0620** (CNTT, Không dấu): _tang trinh dien trong mo hinh OSI co chuc nang gi_

- BM25 (âm tiết): (1) ✗ Mặt Trăng; (2) ✗ Đà Nẵng; (3) ✗ Mô hình OSI; (4) ✗ Mô hình OSI; (5) ✗ Mô hình OSI
- Dense (e5 v2): (1) ✗ Mô hình OSI; (2) ✗ Mô hình OSI; (3) ✗ Mô hình OSI; (4) ✗ Mô hình OSI; (5) ✗ Mô hình OSI
- Adaptive Hybrid: (1) ✗ Mô hình OSI; (2) ✗ Mô hình OSI; (3) ✗ Mô hình OSI; (4) ✗ Mô hình OSI; (5) ✗ Mô hình OSI
- Ghi chú của LLM (Mô hình OSI): chức năng tầng trình diễn: dịch định dạng, chuyển đổi, nén, mã hóa
- Ghi chú của LLM (Mô hình OSI): chỉ còn một phần danh sách chức năng: nén, mã hóa

### 4.3 Thiếu nhãn: Adaptive Hybrid trả về passage liên quan mà nhãn A1 không ghi nhận (24 câu)

**Q0123** (Giáo dục, Diễn đạt lại): _Điều kiện đầu vào bắt buộc để vào hầu hết các cơ sở giáo dục đại học là gì?_

- Adaptive Hybrid: (1) ✓✓ Giáo dục bậc cao [A1: kề]; (2) ✓✓ Giáo dục bậc cao [A1: gốc]; (3) ✗ Giáo dục Việt Nam; (4) ✗ Thạc sĩ; (5) ✓ Giáo dục Việt Nam
- Ghi chú của LLM (Giáo dục bậc cao): Nêu rõ điều kiện nhập học căn bản là hoàn thành giáo dục trung học
- Ghi chú của LLM (Giáo dục bậc cao): Nêu rõ điều kiện nhập học căn bản là hoàn thành giáo dục trung học
- Ghi chú của LLM (Giáo dục Việt Nam): Nêu điều kiện tốt nghiệp THPT/tương đương nhưng chỉ cho Việt Nam, không phải 'hầu hết cơ sở'

**Q0120** (Giáo dục, Tham chiếu): _Thời hạn tối đa được phép học sau kỳ tốt nghiệp trung học phổ thông để vào đại học là bao nhiêu tháng?_

- Adaptive Hybrid: (1) ✓✓ Giáo dục trung học [A1: kề]; (2) ✓✓ Giáo dục trung học; (3) ✗ Kỳ thi tốt nghiệp trung học phổ thông; (4) ✗ Kỳ thi tốt nghiệp trung học phổ thông; (5) ✓ Giáo dục trung học [A1: gốc]
- Ghi chú của LLM (Giáo dục trung học): Có câu 'tối đa 10 tháng sau khi tốt nghiệp THPT'; câu hỏi dựa trên văn bản nguồn lủng củng, ý nghĩa mơ hồ
- Ghi chú của LLM (Giáo dục trung học): Có câu 'tối đa 10 tháng sau khi tốt nghiệp THPT'; câu hỏi dựa trên văn bản nguồn lủng củng, ý nghĩa mơ hồ
- Ghi chú của LLM (Giáo dục trung học): Chỉ có mảnh 'tối đa 10 tháng sau khi tốt nghiệp THPT', thiếu ngữ cảnh

**Q0966** (Giáo dục, Diễn đạt lại): _Giáo dục mầm non kéo dài đến khi nào và quan trọng vì lý do gì?_

- Adaptive Hybrid: (1) ✓ Giáo dục Việt Nam; (2) ✓✓ Giáo dục [A1: kề]; (3) ✓ Giáo dục Việt Nam; (4) ✓✓ Trường mẫu giáo; (5) ✓ Giáo dục [A1: gốc]
- Ghi chú của LLM (Giáo dục): Mầm non đến 2-5 tuổi khi vào tiểu học; quan trọng vì là giai đoạn hình thành nhân cách
- Ghi chú của LLM (Giáo dục): Có câu về độ tuổi và tầm quan trọng nhưng đầu câu bị cắt, mất chủ thể mầm non
- Ghi chú của LLM (Giáo dục Việt Nam): Chỉ nêu độ tuổi 3-6 của giáo dục mầm non, không nói tầm quan trọng
- Ghi chú của LLM (Giáo dục Việt Nam): Chỉ nêu mục tiêu/tầm quan trọng của mầm non, không nêu thời gian kéo dài
- Ghi chú của LLM (Trường mẫu giáo): Mầm non nhận trẻ đến 6 tuổi; giúp hình thành yếu tố đầu tiên của nhân cách, chuẩn bị vào lớp 1

**Q0017** (Giáo dục, Nguyên văn): _Vì sao tâm lý giáo dục không được nói đến nhiều trong sách giáo khoa nhập môn tâm lý học?_

- Adaptive Hybrid: (1) ✓ Giáo dục [A1: kề]; (2) ✓✓ Tâm lý học giáo dục; (3) ✓✓ Giáo dục [A1: gốc]; (4) ✓✓ Tâm lý học giáo dục; (5) ✓✓ Tâm lý học giáo dục
- Ghi chú của LLM (Tâm lý học giáo dục): Nêu lý do: khoa tâm lý giáo dục đặt trong khoa giáo dục
- Ghi chú của LLM (Tâm lý học giáo dục): Nêu lý do: khoa tâm lý giáo dục đặt trong khoa giáo dục
- Ghi chú của LLM (Tâm lý học giáo dục): Đầu đoạn nêu lý do: (khoa tâm) lý giáo dục đặt trong khoa giáo dục
- Ghi chú của LLM (Giáo dục): Nêu lý do: khoa tâm lý giáo dục thường nằm trong trường/khoa giáo dục
- Ghi chú của LLM (Giáo dục): Có phần cuối câu lý do nhưng thiếu chủ ngữ (bị cắt ở ranh giới đoạn)

