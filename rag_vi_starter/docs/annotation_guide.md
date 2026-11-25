# Hướng dẫn gán nhãn truy xuất

## Trình tự đúng
1. Chọn và kiểm tra tài liệu có nguồn gốc/quyền sử dụng rõ.
2. Tiền xử lý/chia passage một lần; đóng băng `manifest.json` và `passages.jsonl`.
3. Soạn câu hỏi tự nhiên bằng tiếng Việt dựa trên nội dung thực tế, không tự bịa câu trả lời.
4. Tìm TẤT CẢ passages liên quan (không chỉ passage đầu tiên đúng) và kiểm tra thủ công.
5. Gán nhãn 0 = không liên quan, 1 = chứa một phần bằng chứng hữu ích, 2 = trực tiếp/đủ bằng chứng trả lời. Chỉ cần lưu các cặp có nhãn > 0 nếu chọn qrels kiểu sparse.
6. Người thứ hai kiểm tra một mẫu nhãn, bất đồng phải giải quyết có ghi chú.
7. Tách queries thành `dev` (chỉnh tham số) và `test` (chỉ dùng đo kết quả cuối); không đặt các câu hỏi gần như trùng nhau sang hai tập.

## Định dạng dữ liệu
queries.jsonl: mỗi dòng `{"query_id":"Q0001", "query":"...", "domain":"education", "query_type":"paraphrase", "split":"dev"}`.
qrels.jsonl: mỗi dòng `{"query_id":"Q0001", "passage_id":"EDU_xxx_P0004", "relevance":2}`.

- `passage_id` PHẢI tồn tại trong `data/processed/passages.jsonl`.
- Nếu muốn thêm câu hỏi không có đáp án, đánh dấu riêng `has_answer:false` và báo cáo một chỉ số abstention/no-answer khác; không trộn vào mẫu số Recall/MRR/nDCG đánh giá câu hỏi có câu trả lời.
- Không sử dụng một câu hỏi duy nhất chỉ vì từ khóa của nó khớp đúng tên mục. Hãy có câu hỏi theo nguyên văn, diễn đạt lại, thuật ngữ và có/không dấu khi phù hợp.
- Ghi rõ trạng thái hiệu lực/ngày cập nhật cho dữ liệu pháp luật; không đánh giá câu trả lời theo luật hiện hành nếu tài liệu chụp tại thời điểm cũ.
