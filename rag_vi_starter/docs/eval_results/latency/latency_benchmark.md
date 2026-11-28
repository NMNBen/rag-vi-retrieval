# Đo chi phí truy xuất: độ trễ, bộ nhớ, xây chỉ mục

- Máy: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel, 10 nhân / 12 luồng, RAM 15.7 GB, chỉ CPU; Windows-11-10.0.26300-SP0
- Python 3.13.2, torch 2.15.0+cpu (10 luồng)
- Mô hình dense: `local:e5-vi-finetuned-v2`; 4743 passage; 696 câu hỏi split=test, mỗi câu chạy tuần tự (batch = 1), làm nóng 20 câu trước khi đo; lấy top-20; với mỗi câu, các retriever chạy xen kẽ theo thứ tự ngẫu nhiên (seed=42)
- Độ trễ tính từ lúc nhận chuỗi câu hỏi tới khi có danh sách passage_id (gồm tách từ, mã hóa câu hỏi, chấm điểm, gộp RRF)

## Độ trễ truy vấn và chất lượng

| Retriever | TB (ms) | p50 | p95 | p99 | Max | Truy vấn/giây | NDCG@10 | MRR@10 | Recall@10 |
|---|---|---|---|---|---|---|---|---|---|
| BM25 (âm tiết) | 6.8 | 6.9 | 10.9 | 13.5 | 15.8 | 147 | 0.591 | 0.732 | 0.884 |
| BM25-noaccent | 9.2 | 9.0 | 13.9 | 17.7 | 24.9 | 109 | 0.588 | 0.732 | 0.905 |
| Dense | 58.7 | 58.3 | 89.5 | 113.8 | 145.2 | 17 | 0.658 | 0.790 | 0.917 |
| Hybrid-RRF | 73.5 | 71.2 | 108.7 | 133.6 | 176.8 | 14 | 0.667 | 0.802 | 0.943 |
| Hybrid-RRF (opt.) | 68.3 | 68.7 | 108.8 | 154.5 | 268.9 | 15 | 0.701 | 0.839 | 0.963 |

### Phân rã độ trễ của Dense

| Thành phần | TB (ms) | p50 | p95 |
|---|---|---|---|
| Mã hóa câu hỏi (mô hình) | 58.07 | 57.66 | 88.78 |
| Tích vô hướng + chọn top-k (numpy) | 0.61 | 0.55 | 0.83 |

## Bộ nhớ (RSS của tiến trình)

| Bước | RSS sau bước (MB) | Tăng thêm (MB) | Thời gian (s) |
|---|---|---|---|
| Python + thư viện cơ bản | 32 |  |  |
| + nạp corpus và câu hỏi | 52 | +20 | 0.1 |
| + 2 chỉ mục BM25 (có dấu, không dấu) | 154 | +101 | 0.8 |
| + mô hình dense + ma trận embedding | 1876 | +1722 | 21.8 |
| Sau khi chạy toàn bộ truy vấn | 1886 | +10 |  |

Đỉnh bộ nhớ (peak working set): **1945 MB**. Riêng ma trận embedding (4743, 768): 13.9 MB (float32).

## Chi phí xây chỉ mục (một lần, offline)

| Chỉ mục | Thời gian |
|---|---|
| BM25 âm tiết | 0.3 s |
| BM25 không dấu | 0.5 s |
| Embedding dense 4743 passage bằng `intfloat/multilingual-e5-base` (CPU, lúc tạo cache) | 1007 s (~17 phút) |
| Embedding dense 4743 passage bằng `local:e5-vi-finetuned-v2` (CPU, lúc tạo cache) | 1700 s (~28 phút) |
| Embedding dense 4743 passage bằng `local:e5-vi-finetuned` (CPU, lúc tạo cache) | 1064 s (~18 phút) |
| Nạp mô hình dense + cache embedding (mỗi lần khởi động) | 21.8 s |

Các mô hình dense cùng kiến trúc e5-base nên chi phí mã hóa như nhau về lý thuyết; chênh lệch giữa các lần do tải của máy lúc chạy.

![Đánh đổi chất lượng – độ trễ](latency_tradeoff.png)
