# Repository Guidelines

## Cấu trúc dự án

Dự án sinh phương án nhiễu cho bài toán Số và Đại số tiếng Việt lớp 5–9 (phạm vi trong `data/maindata/guide.txt`). `README.md` mô tả luồng xử lý; dự án dùng Python 3.13. Đặt mã nguồn trong `src/math_distractors/`, mã chuẩn bị dữ liệu trong `scripts/` và bài kiểm thử trong `tests/<tên-thành-viên>/`.

`data/labels/` chứa danh mục dạng bài và lỗi. `data/maindata/` chứa bảng mẫu `student_error_counts.csv` và hai bảng tỷ lệ suy ra từ đó. `data/embeddings/` dành cho vector và chỉ mục hàng tương ứng. `docs/` chứa tài liệu dùng chung giữa các phần.

## Hợp đồng dữ liệu giữa hai phần

Phần sinh đáp án nhiễu (`models.py`, `call_api_and_prompt/`) và phần xử lý kết quả (`validation.py`, `__main__.py`, `scoring.py`) trao đổi dữ liệu theo `docs/data_contract.md`. Đọc tài liệu đó trước khi thêm, đổi tên hay xoá trường dữ liệu, đổi mã lý do loại hoặc đổi cách so sánh đáp án. Thay đổi phá tương thích phải tăng `contract_version` và báo người còn lại.

## Lệnh phát triển

Kiểm tra cú pháp JSON từ thư mục gốc.

```sh
python -m json.tool data/labels/problem_types.json
python -m json.tool data/labels/errors_labels.json
```

Định dạng và kiểm tra PEP 8 bằng `ruff format .` và `ruff check .` (cấu hình trong `pyproject.toml`). `scripts/build_stats.py` tạo lại bảng tỷ lệ; `scripts/build_embeddings.py` tạo lại vector và chỉ mục. CLI `python -m math_distractors --input cau.json` sinh, lọc, chấm điểm và xếp hạng đáp án nhiễu; cần chạy `scripts/build_embeddings.py` và đặt các biến `MATHDISTRACT_LLM_*` (xem `README.md`).

## Quy ước mã nguồn và dữ liệu

- Thụt lề 4 dấu cách. Dùng `snake_case` cho mô-đun và hàm Python, `PascalCase` cho lớp. Lưu dữ liệu tiếng Việt bằng UTF-8.
- Giữ mã nhãn viết hoa ổn định, ví dụ `SAITHUTUTINH`, và đồng nhất giữa danh mục và CSV. Tạo lại vector và chỉ mục hàng cùng nhau.
- Khi gộp thống kê, chỉ cộng `wrong_attempt_count` một lần cho mỗi cặp bộ dữ liệu và dạng bài. Tỷ lệ chung chỉ tính trên các dạng bài có thể gặp lỗi đó.
- Giữ bước gốc, bước bị sửa sai và phép tính tiếp theo để truy vết từng đáp án sinh ra.

## Kiểm thử

Đặt tên tệp kiểm thử theo mẫu `test_*.py`. Chạy kiểm thử dùng thư viện chuẩn bằng `python -m unittest discover -s tests`. Mỗi thư mục kiểm thử có `__init__.py` tự thêm `src/` vào `sys.path`. Dùng dữ liệu học sinh và phản hồi LLM giả lập. Kiểm tra đáp án tương đương (`45` và `45.0`), một lượt mắc nhiều lỗi, và tỷ lệ `SAITHUTUTINH` là `3/5` theo dạng bài và `5/11` khi gộp. Chưa quy định độ bao phủ.

## Commit và pull request

Viết tiêu đề commit ngắn, bắt đầu bằng động từ, ví dụ `Thêm ví dụ lỗi so sánh biểu thức`. Trong pull request, mô tả thay đổi, liệt kê kiểm tra đã chạy và liên kết issue nếu có. Với thay đổi dữ liệu, nêu rõ nhãn, số đếm hoặc bảng tỷ lệ đã cập nhật.
