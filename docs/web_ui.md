# Giao diện web cục bộ MathDistract

Giao diện web cục bộ (Flask + HTML/CSS/JS thuần) có hai chế độ:

1. **Nhập đề có sẵn** — nhập `question`, `solution` (mỗi bước một dòng), `answer`;
   gọi `build_result` hiện có và hiển thị dạng bài, `ranked`, `rejected`.
2. **Sinh đề theo lớp** — chọn lớp 5–9, chủ đề, dạng bài, độ khó, số câu và
   `seed` tuỳ chọn; gọi `generate_questions` hiện có và hiển thị từng câu đạt
   kèm kiểm tra G1–G4, đáp án nhiễu và danh sách `failed`.

Mọi kết quả mang nhãn dữ liệu mô phỏng `data_source: "simulated"`.

## Cài đặt và chạy

Cài extra `web` (bỏ qua nếu máy đã có Flask 3.x):

```sh
python -m pip install -e ".[web]"
```

Chạy máy chủ:

```sh
python -m math_distractors.web
```

Mở `http://127.0.0.1:8000`.

Tuỳ chọn dòng lệnh:

- `--host` (mặc định `127.0.0.1`)
- `--port` (mặc định `8000`, khoảng 1–65535)
- `--max-methods` (mặc định `2`; cấu hình khi khởi động server, không có trên
  form)

Chỉ dùng cục bộ. Giao diện không có đăng nhập và không thiết kế để mở ra mạng
ngoài; không đổi `--host` thành địa chỉ công khai.

Nếu thiếu Flask, lệnh in `Thiếu Flask. Cài bằng: python -m pip install -e ".[web]"`
và trả mã thoát `2`.

## Cấu hình LLM

Cần `MATHDISTRACT_LLM_API_KEY`, `MATHDISTRACT_LLM_MODEL` (và
`MATHDISTRACT_LLM_BASE_URL` nếu không dùng OpenAI) trong tệp `.env` ở gốc repo
hoặc biến môi trường. Không commit `.env`. Giao diện không bao giờ trả hay hiển
thị API key; lỗi cấu hình chỉ báo tên biến còn thiếu.

## Trường nhập

Chế độ nhập đề: `question` (chuỗi khác rỗng), `solution` (mỗi dòng một bước,
xoá dòng trống), `answer` (chuỗi khác rỗng). Không nhận trường lạ.

Chế độ sinh đề:

- `level` (bắt buộc, 5–9).
- `topic_id` (tuỳ chọn; danh sách lọc theo lớp).
- `problem_type_id` (tuỳ chọn; lọc theo lớp và chủ đề đã chọn).
- `difficulty` (`NHAN_BIET`, `THONG_HIEU`, `VAN_DUNG`; mặc định `THONG_HIEU`).
- `count` (1–20, mặc định 1).
- `seed` (số nguyên, tuỳ chọn; để trống thì không gửi trường này).

Kết quả hiển thị bảng `ranked`, `rejected` (với `steps`, `score1`/`score2`,
`correct_step → wrong_step`), thẻ từng câu với `verification`, bảng `failed`,
và phần `<details>` JSON gốc. Nút **Sao chép JSON** và **Tải JSON** dùng cho
kết quả gần nhất (`mathdistract-input.json` hoặc `mathdistract-generate.json`).

## API

### `GET /`

Trang HTML giao diện hai tab. Không dùng CDN hay tài nguyên ngoài.

### `GET /api/catalog`

Trả danh mục cho dropdown:

```json
{
  "levels": [5, 6, 7, 8, 9],
  "min_count": 1,
  "max_count": 20,
  "difficulties": ["NHAN_BIET", "THONG_HIEU", "VAN_DUNG"],
  "topics": [
    {
      "topic_id": "SOTHAPPHAN",
      "name": "Số thập phân",
      "grades": [5, 6],
      "problem_types": [
        {
          "problem_type_id": "DOIDONVI",
          "name": "Đổi đơn vị đo",
          "grades": [5, 6]
        }
      ]
    }
  ]
}
```

Thứ tự chủ đề/dạng bài theo `problem_types.json`. Chủ đề không có dạng bài nào
có lớp hợp lệ bị bỏ. Catalog được cache trong vòng đời một server; khởi động
lại server sau khi sửa `levels.json`/`problem_types.json`.

### `POST /api/distractors`

Request:

```json
{
  "question": "Giải phương trình 2x + 3 = 11.",
  "solution": ["2x = 8", "x = 4"],
  "answer": "4"
}
```

Trả đúng dict của `build_result` (`contract_version`, `input`,
`problem_type_id`, `dataset_id`, `data_source`, `ranked`, `rejected`).

### `POST /api/generate`

Request:

```json
{"level": 8, "problem_type_id": "GIAIPHUONGTRINHDANGAXB0", "count": 1}
```

Trả đúng dict của `generate_questions` (`contract_version: 1`,
`mode: "generate"`, `level`, `difficulty`, `questions`, `failed`).

## Mã lỗi

Lỗi trả JSON `{"error": {"code": "...", "message": "..."}}` bằng tiếng Việt.
Response không bao giờ chứa API key hay biến môi trường.

| Tình huống | HTTP | `code` | Ý nghĩa |
|---|---|---|---|
| `ValueError` (JSON sai, thiếu/sai trường, tổ hợp lớp–chủ đề–dạng bài sai) | 400 | `invalid_input` | đầu vào không hợp lệ |
| Body vượt 1 MiB | 413 | `payload_too_large` | dữ liệu gửi lên quá lớn |
| `LLMConfigError` | 503 | `llm_config` | thiếu cấu hình LLM |
| `LLMError` | 502 | `llm_error` | lỗi gọi LLM |
| `StatsUnavailableError` | 500 | `stats_unavailable` | thiếu bảng thống kê |
| `OSError` | 500 | `io_error` | lỗi đọc/ghi tệp |
| Lỗi không lường trước | 500 | `internal_error` | lỗi máy chủ; chỉ log server, không đưa chi tiết ra client |

## Giới hạn

- Chạy cục bộ cho một người dùng; không có đăng nhập.
- Các yêu cầu nặng được tuần tự hoá bằng khoá nội bộ, nên yêu cầu sau phải chờ
  yêu cầu trước xong.
- Lần đầu nạp model embedding có thể mất khoảng 1 phút.
- Mỗi câu sinh cần nhiều lời gọi LLM nên `count` lớn tốn thời gian và chi phí.
- Kết quả là dữ liệu mô phỏng (`data_source: "simulated"`).
- Kiểm tra toán dựa trên LLM giải độc lập và nhãn embedding top-3.
- `max_methods` chỉ đặt khi khởi động server (`--max-methods`), không có trên
  form.
- Tổ hợp lớp–chủ đề–dạng bài được kiểm tra trước khi nạp model; request sai bị
  từ chối với mã 400.
