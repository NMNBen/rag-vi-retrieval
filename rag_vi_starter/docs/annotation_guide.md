# Hướng dẫn gán nhãn truy xuất

## Trình tự đúng
1. Chọn và kiểm tra tài liệu có nguồn gốc/quyền sử dụng rõ.
2. Tiền xử lý/chia passage một lần; đóng băng `manifest.json` và `passages.jsonl`.
3. Soạn câu hỏi tự nhiên bằng tiếng Việt dựa trên nội dung thực tế, không tự bịa câu trả lời.
4. Tìm TẤT CẢ passages liên quan (không chỉ passage đầu tiên đúng) và kiểm tra thủ công.
5. Gán nhãn 0 = không liên quan, 1 = chứa một phần bằng chứng hữu ích, 2 = trực tiếp/đủ bằng chứng trả lời. Chỉ cần lưu các cặp có nhãn > 0 nếu chọn qrels kiểu sparse.
6. Người thứ hai kiểm tra một mẫu nhãn, bất đồng phải giải quyết có ghi chú.
7. Tách queries thành `dev` (chỉnh tham số) và `test` (chỉ dùng đo kết quả cuối); không đặt các câu hỏi gần như trùng nhau sang hai tập.

## Quy trình với công cụ (corpus `multidomain-v3`, tag git `corpus-v3`)

```powershell
# B1. Soạn câu hỏi (tab 1): mở http://127.0.0.1:8765
python scripts/labeling/annotate_app.py --annotator A1
# B2. TẮT app (Ctrl+C), tạo pool ứng viên: top-10 BM25 + BM25 không dấu + dense (e5-base) + seed ± 1
python scripts/labeling/pool_candidates.py
# B3. Mở lại app, chấm nhãn (tab 2) TẤT CẢ ứng viên của mỗi câu hỏi
python scripts/labeling/annotate_app.py --annotator A1
# B4. TẮT app, xuất qrels + gán split dev/test + báo cáo độ phủ/đồng thuận
python scripts/labeling/export_qrels.py --primary A1
python scripts/corpus/audit_dataset.py
```

Có thể làm theo đợt (vd. 40 câu hỏi một đợt): pool chỉ THÊM ứng viên cho câu hỏi mới; split đã gán được giữ nguyên.
Lần đầu chạy pool sẽ tải mô hình (~1,1 GB) và mã hóa toàn bộ passage trên CPU (vài phút); các lần sau dùng cache trong `indexes/`.

### Mục tiêu số lượng (200–300 câu hỏi)
- Mỗi lĩnh vực ~60–75 câu; bảng trong tab 1 hiển thị số câu theo lĩnh vực × dạng, ưu tiên ô còn ít.
- Dạng câu hỏi (`query_type`) — cần đủ mỗi dạng để phân tích phương pháp nào hợp dạng nào:

| Mã | Ý nghĩa | Ví dụ |
|---|---|---|
| `verbatim` | gần nguyên văn, nhiều từ trùng | "Luật Căn cước quy định về những nội dung gì?" |
| `paraphrase` | diễn đạt lại, ít từ trùng | "Khi nào tôi phải làm lại thẻ căn cước?" |
| `terminology` | thuật ngữ, viết tắt, tiếng Anh | "precision và recall khác nhau thế nào?" |
| `reference` | số hiệu, Điều, tên riêng, mã | "Điều 23 Luật Căn cước nói gì?" |
| `keyword` | truy vấn ngắn kiểu từ khóa | "cấp đổi thẻ căn cước" |
| `no_diacritics` | không dấu (nút "Bỏ dấu") | "the can cuoc cap doi khi nao" |

- ~5–10% câu `has_answer:false` (tick "Không có đáp án") để kiểm tra hành vi khi corpus không chứa thông tin.
- Không viết hai câu gần như giống nhau chỉ khác dạng nếu không cần; nếu có (vd. bản có dấu và không dấu), chúng tự động cùng split vì cùng tài liệu nguồn.

### Quy tắc chấm
- Chấm theo **nội dung passage**, không theo tiêu đề tài liệu. Ứng viên hiển thị theo thứ tự giả ngẫu nhiên, không cho biết hệ thống nào tìm ra (chấm "mù").
- Passage chồng lấn: đoạn kề passage nguồn thường cũng chứa câu trả lời; chấm độc lập từng đoạn.
- 2 = đọc riêng passage này là trả lời được; 1 = có một phần/bằng chứng hỗ trợ nhưng chưa đủ; 0 = không giúp trả lời (kể cả cùng chủ đề).
- Nếu biết passage liên quan nằm ngoài pool, dùng ô "Tìm thêm" để thêm vào pool rồi chấm (giảm pooling bias).
- Tài liệu `dịch máy`: chấm theo ý nghĩa, bỏ qua lỗi thuật ngữ do dịch.
- Người thứ hai (kiểm tra nhãn tự động A1): `python scripts/labeling/make_audit_sample.py` tạo mẫu 60 câu test (15/lĩnh vực; ứng viên = hợp top-5 của 5 retriever ∪ nhãn A1), rồi `python scripts/labeling/annotate_app.py --annotator A2 --audit data/eval/audit_sample.json` (tab 2) để chấm mù; xong chạy `python scripts/labeling/audit_report.py` (đồng thuận, κ, phân loại bất đồng, xếp hạng retriever theo nhãn A2, ca phân tích lỗi). Không mở `audit_sample.json` trước khi chấm xong (tệp có nhãn A1). Chế độ audit không cho loại bỏ câu hỏi — ghi chú vào ô ghi chú thay vào đó. Nhãn A2 không thay đổi `qrels.jsonl` (bộ test giữ nguyên).

### Tệp sinh ra (`data/eval/`)
- `queries.jsonl` — câu hỏi; `split` được gán bởi `export_qrels.py`; `status: dropped` = đã loại.
- `pool.jsonl` — ứng viên mỗi câu hỏi + hệ thống/thứ hạng tìm ra (`via`), dùng để phân tích độ phủ pool.
- `judgments.jsonl` — nhật ký mọi lần chấm (chỉ ghi thêm); nhãn mới nhất có hiệu lực.
- `qrels.jsonl` — nhãn chính thức (relevance > 0), dùng cho đánh giá.

## Định dạng dữ liệu
queries.jsonl: mỗi dòng `{"query_id":"Q0001", "query":"...", "domain":"education", "query_type":"paraphrase", "split":"dev"}`.
qrels.jsonl: mỗi dòng `{"query_id":"Q0001", "passage_id":"EDU_xxx_P0004", "relevance":2}`.

- `passage_id` PHẢI tồn tại trong `data/processed/passages.jsonl`.
- Nếu muốn thêm câu hỏi không có đáp án, đánh dấu riêng `has_answer:false` và báo cáo một chỉ số abstention/no-answer khác; không trộn vào mẫu số Recall/MRR/nDCG đánh giá câu hỏi có câu trả lời.
- Không sử dụng một câu hỏi duy nhất chỉ vì từ khóa của nó khớp đúng tên mục. Hãy có câu hỏi theo nguyên văn, diễn đạt lại, thuật ngữ và có/không dấu khi phù hợp.
- Ghi rõ trạng thái hiệu lực/ngày cập nhật cho dữ liệu pháp luật; không đánh giá câu trả lời theo luật hiện hành nếu tài liệu chụp tại thời điểm cũ.
