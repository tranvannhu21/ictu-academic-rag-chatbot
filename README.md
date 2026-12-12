# ICTU Academic RAG Chatbot

**Đề tài:** Xây dựng chatbot hỏi đáp học vụ cho sinh viên Trường Đại học CNTT&TT (ICTU) dựa trên RAG và đánh giá các mô hình embedding tiếng Việt.

- **Sinh viên thực hiện:** Trần Văn Nhu (DTC235200572 – CNTT K22C)
- **Giảng viên hướng dẫn:** TS. Nguyễn Tuấn Linh
- **Thời gian thực hiện:** 10 tuần (12/11/2026 – 20/01/2027)

## Mục tiêu chính
1. **Hệ thống RAG hỏi đáp học vụ:** Hỗ trợ tra cứu chính xác 4 mảng từ nguồn công khai chính thức của ICTU hoặc nguồn do Khoa/GVHD duyệt:
   - Quy chế đào tạo
   - Quy định học phí
   - Học bổng
   - Danh mục biểu mẫu hành chính (trả về tên, mô tả mục đích sử dụng và URL tải chính thức; không tự điền hay nộp đơn).
   - Khi thiếu căn cứ hoặc ngoài phạm vi, hệ thống từ chối trả lời (không bịa đặt thông tin hay liên kết).
2. **Thực nghiệm đánh giá 3 cấu hình embedding** (cố định LLM sinh câu trả lời `Qwen2.5-7B-Instruct`):
   - `bkai-foundation-models/vietnamese-bi-encoder`
   - `BAAI/bge-m3`
   - 01 mô hình embedding được tinh chỉnh (fine-tune) trên tập cặp câu hỏi – đoạn nguồn tách biệt hoàn toàn với tập kiểm thử.
   - Đánh giá trên tập kiểm thử $\ge 100$ câu hỏi theo: `Recall@3`, `MRR`, tỷ lệ trích dẫn đúng, tỷ lệ tìm đúng biểu mẫu, tỷ lệ liên kết mở được, độ bám sát ngữ cảnh (3 mức) và thời gian phản hồi.
3. **Ứng dụng web tối giản:** Màn hình hỏi đáp có trích dẫn nguồn & kết quả biểu mẫu kèm link tải; trang quản trị cập nhật tài liệu và danh mục liên kết.

## Cấu trúc thư mục

```text
├── data/
│   ├── raw/                  # Tài liệu gốc (PDF/Word) theo 4 mảng + manifest & catalog biểu mẫu
│   │   ├── quy_che/
│   │   ├── hoc_phi/
│   │   ├── hoc_bong/
│   │   ├── bieu_mau/
│   │   ├── bieu_mau_catalog.json
│   │   └── sources_manifest.json
│   ├── processed/            # Văn bản đã làm sạch và các bộ chunk theo kích thước thử nghiệm
│   └── eval/
│       ├── train_pairs.json  # Tập cặp câu hỏi - đoạn nguồn để fine-tune embedding
│       └── test_set.json     # Bộ >= 100 câu hỏi kiểm thử (tách biệt hoàn toàn với train)
├── notebooks/                # Thực nghiệm 3 cấu hình embedding, khảo sát chunk_size & top-k
├── results/                  # Kết quả thực nghiệm (Recall@3, MRR, phân tích lỗi)
├── backend/                  # Pipeline RAG & API hỏi đáp / quản trị
├── frontend/                 # Giao diện web hỏi đáp & trang quản trị
└── docs/                     # Khảo sát SV, đặc tả, kiến trúc RAG, hướng dẫn cài đặt & báo cáo
```

## Hướng dẫn cài đặt và chạy local

### 1. Cài đặt môi trường Python
```bash
pip install -r requirements.txt
```
> Lưu ý: Dense retrieval sử dụng `sentence-transformers` (mặc định `BAAI/bge-m3`). Khi chạy lần đầu, hệ thống sẽ tính embedding cho toàn bộ chunk và biểu mẫu rồi lưu vào thư mục `vector_store/` (`chunks_embeddings.npy`, `forms_embeddings.npy`, `metadata.json`). Bạn cũng có thể tạo sẵn `vector_store/` trên Google Colab rồi chép về thư mục gốc dự án.

### 2. Cấu hình biến môi trường
- `ADMIN_TOKEN` *(bắt buộc cho trang Quản trị)*: mã xác thực gửi qua header `X-Admin-Token`. Nếu không đặt, các API quản trị sẽ bị khóa (`HTTP 503`).
- `EMBEDDING_MODEL` *(tùy chọn, mặc định `BAAI/bge-m3`)*: chọn mô hình embedding (`BAAI/bge-m3`, `bkai-foundation-models/vietnamese-bi-encoder`, hoặc đường dẫn model fine-tune).
- `VECTOR_STORE_DIR` *(tùy chọn, mặc định `./vector_store`)*.
- `SIMILARITY_THRESHOLD` *(tùy chọn, mặc định `0.35`)*: ngưỡng tương đồng cosine để từ chối câu hỏi thiếu căn cứ.
- `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` *(tùy chọn, mặc định `Qwen/Qwen2.5-7B-Instruct`)*: endpoint OpenAI-compatible của Qwen. Nếu không cấu hình hoặc không kết nối được, hệ thống tự chuyển sang chế độ trích đoạn văn bản và thông báo rõ trên giao diện.

Ví dụ trên PowerShell:
```powershell
$env:ADMIN_TOKEN = "your-secret-token"
$env:EMBEDDING_MODEL = "BAAI/bge-m3"
# Tùy chọn nếu có server Qwen2.5-7B-Instruct:
# $env:LLM_BASE_URL = "http://localhost:8001/v1"
```

### 3. Build giao diện (nếu có chỉnh sửa `frontend/src`) & chạy server
```bash
cd frontend
npm install
npm run build
cd ..
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Sau đó mở trình duyệt tại `http://127.0.0.1:8000`.
