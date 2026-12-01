# Vietnamese Multi-domain RAG Retrieval — Starter Kit

Bộ dữ liệu và pipeline cho đề tài đánh giá BM25, Dense Retrieval, Hybrid-RRF, Adaptive Hybrid Retrieval trên dữ liệu tiếng Việt đa lĩnh vực. Đã có corpus (xem `data/processed/manifest.json`), bộ 1009 câu hỏi có nhãn (dev 310 / test 696), đánh giá 5 phương pháp truy xuất, mô hình e5 fine-tune, kiểm định thống kê, đo độ trễ/bộ nhớ và demo web (mục 7).

### Trạng thái dữ liệu (corpus `multidomain-v3`)

| Lĩnh vực | Tài liệu | Passage | Nguồn |
|---|---|---|---|
| education | 50 | 786 | Wikipedia tiếng Việt (CC BY-SA 4.0) |
| it | 50 | 768 | Google ML Crash Course, Google Python Class (CC BY 4.0, **20 trang là bản dịch máy**), VOER SQL (CC BY 3.0), Wikipedia |
| general | 50 | 1618 | Wikipedia tiếng Việt |
| law | 11 | 1571 | 11 luật 2018–2024 (653 Điều), PDF Công báo có lớp text từ vanban.chinhphu.vn — xem `scripts/collect/collect_official_law01.py` (đợt LAW-01, LAW-02) |

Ghi chú khi phân tích:
- Tài liệu education/it/general được cắt còn ~4000 từ đầu (`--max-doc-words`, cắt tại ranh giới đoạn văn; trường `truncated_from_words` ghi độ dài gốc). Văn bản luật không bị cắt.
- Tài liệu `machine_translated: true` có thuật ngữ không nhất quán (vd. accuracy và precision đều dịch là "độ chính xác").
- Văn bản luật là bản gốc tại thời điểm ban hành, `legal_status: NOT_VERIFIED_FOR_AS_OF_DATE`; không dùng để kết luận hiệu lực hiện hành.
- Bị loại ở LAW-02: 6 văn bản PDF scan (43/2019, 46/2019, 68/2020, 49/2019, 57/2020, 44/2019) và 2 văn bản tách 2 tệp PDF (45/2024, 36/2024; có thể ghép thủ công nếu cần).

## 1. Tổ chức

```
rag_vi_starter/
├── ragvi/                 thư viện dùng chung: corpus, tách từ, BM25, dense, retrievers, engine demo, LLM
├── scripts/
│   ├── collect/           thu thập & sửa dữ liệu nguồn (Wikipedia, Google, VOER, văn bản luật, OCR)
│   ├── corpus/            dựng corpus, chia đoạn, kiểm tra chất lượng, EDA
│   ├── labeling/          soạn câu hỏi, pooling, gán nhãn (annotate_app), xuất qrels, kiểm tra nhãn
│   ├── evaluation/        đánh giá retriever, tinh chỉnh Hybrid, kiểm định thống kê, đo độ trễ/RAM
│   └── training/          xuất dữ liệu huấn luyện bi-encoder
├── demo/                  demo web (FastAPI + giao diện trong static/)
├── notebooks/             fine-tune e5 trên Colab (v1, v2 — có output lần chạy)
├── data/
│   ├── raw/<lĩnh vực>/    tài liệu nguồn + metadata
│   ├── processed/         documents.jsonl, passages.jsonl, manifest.json (corpus multidomain-v3)
│   ├── eval/              queries, pool, judgments (A1 tự động, A2 người), judgments_llm, qrels, audit_sample
│   └── train/             triplets.jsonl, pairs_pos.jsonl
├── docs/
│   ├── annotation_guide.md, eda/
│   └── eval_results/      baseline_e5, finetuned_v1, finetuned_v2, hybrid_tuning, significance, latency, audit
├── config/                danh sách tiêu đề Wikipedia cần lấy
├── source_snapshots/      bản lưu HTML/PDF gốc để truy nguồn
├── backups/               legacy_backups_2026-11.zip (bản thử nghiệm pilot cũ, không có trên git)
├── models/, indexes/      mô hình fine-tune và cache embedding (không có trên git)
└── .env                   khóa Gemini (không có trên git; mẫu ở .env.example)
```

## 2. Chuẩn bị môi trường (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu PowerShell không cho activate, dùng lệnh `\.venv\Scripts\python.exe` thay cho `python`.

## 3. Thu thập thử Wikipedia tiếng Việt

Kiểm tra giấy phép và nghĩa vụ ghi công. Cần cung cấp User-Agent có thông tin liên hệ thực (không dùng email ví dụ):

```powershell
python scripts/collect/collect_viwiki.py --user-agent "VietnameseRAGResearch/0.1 (contact: your-real-contact@example.org)"
```

Tên trong `config/wiki_titles.txt` chỉ là chủ đề mẫu, trang có thể thay đổi hoặc trả lỗi API. Chạy online, giữ tần suất thấp, tuân thủ retry/rate limit và điều khoản Wikimedia. Khi gặp thất bại không vượt qua chặn bảo vệ bằng cách lách kỹ thuật.

## 4. Tài liệu thu thập thủ công

1. Tải một tệp `.txt`, `.md` hoặc PDF **có thể trích xuất chữ** vào `data/raw/<domain>/`.
2. Tạo JSON cùng tên gốc nhưng đuôi `.meta.json`. VD: `quy_che.pdf` -> `quy_che.meta.json`.
3. Xem `docs/example_metadata.json` rồi sửa: tiêu đề, URL tài liệu thật, đơn vị xuất bản, giấy phép/quyền sử dụng, ghi chú. `approved_for_research` chỉ bật true sau khi đã kiểm tra và có cơ sở sử dụng, **không phải** do script cấp phép.
4. Không nạp tệp nếu PDF scan chỉ có ảnh, hoặc thiếu quyền sử dụng.

## 5. Chuẩn hóa và chia đoạn

```powershell
python scripts/collect/tag_machine_translation.py          # gắn cờ dịch máy cho trang Google từ snapshot HTML
python scripts/corpus/build_corpus.py --corpus-version multidomain-v3 --chunk-words 180 --overlap-words 40 --max-doc-words 4000
python scripts/corpus/check_corpus_quality.py             # phải in STRUCTURE: PASS
python scripts/corpus/audit_dataset.py
```

Cách chia đoạn (`paragraph-pack-v1+law-article-v1`):

- **Tài liệu thường:** gom các đoạn văn liền nhau thành passage tối đa 180 từ, không cắt ngang đoạn văn (trừ đoạn > 180 từ thì dùng cửa sổ trượt). Passage sau lặp lại tối đa 40 từ cuối của passage trước. Phần đuôi < 30 từ được nhập vào passage trước.
- **Văn bản luật:** bỏ header "CÔNG BÁO/Số…" và khối chữ ký số, nối các dòng bị ngắt do PDF, chia theo **Điều** (một passage không chứa hai Điều). Trường `section` ghi `Chương … > Mục … | Điều …`.
- **Lọc ngoại ngữ:** bỏ đoạn văn ≥ 25 từ có < 10% từ mang dấu tiếng Việt (vd. danh sách tên trường các nước). Không áp dụng cho IT vì code/SQL hợp lệ cũng ít dấu.
- **Bất biến** (được `check_corpus_quality.py` kiểm tra): `passage.text == doc.text.split()[word_start : word_start + word_count]`; `manifest.passages_sha256` khớp tệp passages.
- **Tiêu đề / `section` không ghép vào `text`.** Nếu muốn ghép (thường có lợi cho dense retrieval) thì làm ở bước xây chỉ mục và áp dụng như nhau cho mọi phương pháp; như vậy qrels không bị ảnh hưởng.

Chia theo số từ cách nhau bởi khoảng trắng, không phải tokenizer tiếng Việt; tách từ (pyvi/underthesea) nếu dùng thì thực hiện ở bước index BM25. Nếu thay đổi chunking sau khi gán qrels, **phải gán lại nhãn**.

## 6. Gán nhãn đánh giá

Quy trình đầy đủ và quy tắc chấm: **`docs/annotation_guide.md`**. Tóm tắt:

```powershell
python scripts/labeling/annotate_app.py --annotator A1   # tab 1: soạn câu hỏi từ passage ngẫu nhiên -> http://127.0.0.1:8765
python scripts/labeling/pool_candidates.py               # (tắt app trước) top-10 BM25 + BM25 không dấu + dense + seed ±1
python scripts/labeling/annotate_app.py --annotator A1   # tab 2: chấm 0/1/2 mọi ứng viên (phím 0/1/2, J/K)
python scripts/labeling/export_qrels.py --primary A1     # (tắt app trước) qrels + split dev/test theo tài liệu + kappa
```

Thư viện dùng chung ở `ragvi/` (đọc corpus, tách token, BM25 thuần Python, dense Sentence Transformers, các chiến lược truy xuất ở `ragvi/retrievers.py`).
Chỉ mục BM25 dùng `passage.text`; chỉ mục dense mã hóa `tiêu đề + section + text` (hàm `ragvi.corpus.index_text`).

## 7. Đánh giá, chi phí và demo

```powershell
python scripts/evaluation/evaluate.py --dense                                   # 5 retriever trên test (e5-base)
python scripts/evaluation/evaluate.py --dense-model local:e5-vi-finetuned-v2 --out-dir docs/eval_results/finetuned_v2
python scripts/evaluation/significance_test.py                                  # kiểm định có cặp v2 so với e5-base
python scripts/evaluation/benchmark_latency.py                                  # độ trễ p50/p95, RAM, chi phí xây chỉ mục
python demo/server.py                                                # demo web -> http://127.0.0.1:8000
```

- Mô hình fine-tune (`models/e5-vi-finetuned-v2/`, ~1.1 GB) không có trên git; huấn luyện lại bằng `notebooks/finetune_e5_v2.ipynb` trên Colab. Thiếu mô hình thì demo tự dùng `intfloat/multilingual-e5-base`.
- Lần đầu dùng một mô hình dense, việc mã hóa 4743 passage trên CPU mất ~17–28 phút; sau đó dùng cache trong `indexes/`.
- Hỏi đáp có dẫn nguồn trong demo dùng Gemini API: sao chép `.env.example` thành `.env` và điền `GEMINI_API_KEY` (mặc định `gemini-3.6-flash`, thinking `low`, ~2 giây/câu; nếu model chính quá tải hoặc không trả lời trong 25 giây thì tự chuyển sang `GEMINI_FALLBACK_MODEL` = `gemini-3.5-flash-lite` và bỏ qua model chính 5 phút).
- Giao diện gồm 5 trang (thanh bên trái): Hỏi đáp RAG, Tìm kiếm passage, So sánh phương pháp, Kết quả đánh giá (số liệu từ `docs/eval_results/latency/latency_results.json` + biểu đồ), Về hệ thống. Không có khóa thì demo vẫn chạy phần truy xuất/so sánh.
- Mở thẳng một kết quả để chụp màn hình: `http://127.0.0.1:8000/?q=<câu hỏi>&mode=compare` (`mode` = `search` | `compare` | `ask`).
- Kết quả: `docs/eval_results/` (biểu đồ, `significance/significance_test.md`, `latency/latency_benchmark.md`).

## 8. Quy tắc nghiên cứu

- Đóng băng và version dữ liệu trước đo baseline, giữ nguyên queries/qrels, chunking.
- Điều chỉnh tham số bằng `dev`, không tối ưu trên `test`.
- Ghi URL, giấy phép, ngày tải, tác giả/nơi phát hành, phiên bản; tuân thủ quy định nguồn.
- Tránh trùng tài liệu, nội dung rỗng, PDF scan, lỗi dấu tiếng Việt.
- Dữ liệu luật cần ghi ngày hiệu lực/trạng thái văn bản; dữ liệu giáo dục thay đổi theo năm học.
- Khi viết câu hỏi cho tài liệu dịch máy, dùng thuật ngữ chuẩn tiếng Việt/tiếng Anh thay vì sao chép thuật ngữ dịch sai; ghi nhận các ca lệch thuật ngữ để phân tích lỗi.
- Bản OCR `source_snapshots/official_law01/ocr_review/` (Luật BVDLCN) chất lượng thấp (dính chữ, mất dấu) nên **chưa** đưa vào corpus.
