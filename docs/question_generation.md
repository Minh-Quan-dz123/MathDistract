# Sinh câu hỏi theo lớp

Lệnh `python -m math_distractors generate --input yeucau.json` sinh câu hỏi
mới bằng LLM theo lớp, kiểm tra câu hỏi, rồi chạy luồng sinh đáp án nhiễu hiện
có cho từng câu. Lệnh cũ `python -m math_distractors --input cau.json` giữ
nguyên hành vi và hợp đồng; `contract_version` của cả hai vẫn là `1`.

## 1. Request JSON

Chỉ `level` là bắt buộc.

```json
{
  "level": 8,
  "count": 2,
  "topic_id": "PHUONGTRINHBACNHAT",
  "problem_type_id": "GIAIPHUONGTRINHDANGAXB0",
  "difficulty": "THONG_HIEU",
  "seed": 42
}
```

| Trường | Kiểu | Bắt buộc | Mặc định | Ràng buộc |
|---|---|---|---|---|
| `level` | int | Có | — | 5–9, không nhận `bool`, chuỗi hay số thực |
| `count` | int | Không | 1 | 1–20 |
| `topic_id` | str | Không | — | Có trong danh mục chủ đề và có lớp `level` |
| `problem_type_id` | str | Không | — | Có trong danh mục dạng bài và có lớp `level` |
| `difficulty` | str | Không | `THONG_HIEU` | `NHAN_BIET`, `THONG_HIEU`, `VAN_DUNG` (gợi ý cho LLM) |
| `seed` | int | Không | `None` | Không nhận `bool`; cố định thứ tự chọn dạng bài |

Quy tắc chọn dạng bài:

- Có `problem_type_id`: chỉ sinh đúng dạng đó.
- Chỉ có `topic_id`: gom các dạng bài của chủ đề có lớp `level`.
- Không có cả hai: gom mọi dạng bài có lớp `level`.
- Có cả hai nhưng dạng không thuộc chủ đề: lỗi đầu vào.
- Trường lạ hoặc sai kiểu: lỗi đầu vào (mã thoát 2), không gọi LLM.

## 2. Bảng lớp

Bảng nằm ở `data/labels/levels.json`, tách khỏi
`data/labels/problem_types.json` để không đổi hash danh mục và không phải tạo
lại artifact embedding. Lớp `8–9` nghĩa là dùng được cho cả lớp 8 và lớp 9.

| `topic_id` | Lớp |
|---|---|
| `SOTHAPPHAN` | 5, 6 |
| `CHUYENDONGTHOIGIAN` | 5, 6 |
| `LUYTHUA` | 6, 7 |
| `PHANSO` | 5, 6, 7 |
| `GIATRITUYETDOI` | 7 |
| `DATHUCMOTBIEN` | 7 |
| `PHUONGTRINHBACNHAT` | 8, 9 |
| `BATPHUONGTRINHBACNHAT` | 9 |
| `HAMSOBACNHAT` | 8 |
| `DATHUCNHIEUBIEN` | 8 |
| `HANGDANGTHUC` | 8, 9 |
| `PHANTHUCDAISO` | 8, 9 |
| `PHUONGTRINHVABAITOAN` | 8, 9 |
| `PHUONGTRINHBACHAI` | 9 |
| `HEPHUONGTRINH` | 9 |
| `LAPHEPHUONGTRINH` | 9 |
| `PHUONGTRINHCHUAANOMAU` | 9 |
| `CANBACHAIVACANBACBA` | 7, 9 |
| `HAMSOBACHAI` | 9 |

`topic_grades` là nguồn chính. `problem_type_grades` cho phép ghi đè lớp theo
từng `problem_type_id` (hiện để rỗng). Loader kiểm tra: mọi chủ đề trong danh
mục đều có trong `topic_grades`, không có chủ đề lạ, giá trị lớp là số nguyên
5–9 tăng dần không trùng, khoá ghi đè phải là `problem_type_id` hợp lệ. Chủ đề
có mảng rỗng bị loại khỏi pool.

## 3. Vòng lặp sinh nhiều câu

Một request chạy `count` vòng:

1. Chọn dạng bài đích từ pool, ưu tiên dạng chưa dùng trong lượt này; chỉ lặp
   lại khi pool đã cạn. Pool được sắp theo thứ tự danh mục trước khi dùng
   `random.Random(seed)`, nên cùng `seed` cho cùng thứ tự chọn.
2. Với dạng đích, thử tối đa 3 lần (`max_attempts = 3`):
   - **G1 — Sinh câu hỏi:** gọi LLM (temperature 0.9). Prompt gồm tên, mô tả,
     tối đa 3 ví dụ của dạng đích, `level`, `difficulty`. Kết quả JSON:
     `{"questions": [{"question": "...", "solution": ["..."], "answer": "..."}]}`.
   - **G2 — Cấu trúc và trùng lặp:** đủ ba trường bắt buộc, kiểu đúng,
     `solution` là mảng không rỗng các chuỗi không rỗng, `normalize_answer`
     khác `None`. Câu hỏi chuẩn hoá không được trùng ví dụ trong danh mục hoặc
     câu đã nhận trong cùng request.
   - **G3 — Đáp án độc lập:** gọi LLM lần hai (temperature 0) chỉ với `question`,
     yêu cầu trả `{"answer": "..."}`. So đáp án bằng `answers.answers_equal`
     (ví dụ `45` = `45.0` = `45,0`).
   - **G4 — Dạng bài:** gọi bộ gán nhãn embedding lấy top-3 dạng bài. Chấp nhận
     nếu dạng đích nằm trong top-3, ghi `type_rank` (bắt đầu từ 1).
3. Sau khi nhận câu, chạy luồng sinh đáp án nhiễu hiện có với
   `Q.problem_type_id` ghim bằng dạng bài đích để generator không gán nhãn lại.
4. Hết 3 lần thử mà không nhận được câu: ghi một mục vào `failed`, vẫn chạy
   các vòng sau. Lý do ghi của lần thử cuối.

Mã lý do lỗi (chữ hoa, không dấu):

| Mã | Nghĩa |
|---|---|
| `KHONG_PARSE_DUOC` | Thiếu/sai trường hoặc đáp án rỗng |
| `TRUNG_CAU_HOI` | Trùng ví dụ trong danh mục hoặc câu đã nhận |
| `DAP_AN_KHONG_NHAT_QUAN` | Lần giải độc lập lệch đáp án hoặc parse lỗi |
| `SAI_DANG_BAI` | Dạng đích không có trong top-3 của bộ gán nhãn |

## 4. Response JSON

```json
{
  "contract_version": 1,
  "mode": "generate",
  "level": 8,
  "difficulty": "THONG_HIEU",
  "questions": [
    {
      "question": "...",
      "solution": ["..."],
      "answer": "...",
      "problem_type_id": "...",
      "topic_id": "...",
      "level": 8,
      "difficulty": "THONG_HIEU",
      "data_source": "simulated",
      "verification": {"answer_check": "passed", "type_rank": 2, "attempts": 1},
      "ranked": [
        {
          "rank": 1,
          "final_answer": "...",
          "error_id": "...",
          "score1": 0.0,
          "score2": 0.0,
          "correct_step": "...",
          "wrong_step": "...",
          "steps": ["..."],
          "method_index": 0,
          "step_index": 1
        }
      ],
      "rejected": [
        {"final_answer": "...", "error_id": "...", "reason": "..."}
      ]
    }
  ],
  "failed": [
    {"problem_type_id": "...", "reason": "SAI_DANG_BAI", "attempts": 3}
  ]
}
```

`questions` theo thứ tự vòng lặp; `failed` có thể rỗng. `ranked` và `rejected`
của từng câu dùng đúng cấu trúc của hợp đồng `--input`.

## 5. CLI và chi phí

```sh
python -m math_distractors generate --input yeucau.json
```

Tùy chọn: `--input/-i` (mặc định `-` đọc stdin), `--max-methods` (mặc định 2),
`--indent` (mặc định 2). Mã thoát: `0` thành công, `1` lỗi LLM, `2` lỗi cấu
hình/đầu vào, `3` thiếu bảng thống kê. Lệnh dùng chung một
`DistractorGenerator` mặc định cho cả LLM lẫn bộ gán nhãn nên không nạp thêm
model embedding thứ hai.

Chi phí LLM: mỗi câu cần 1 lần sinh đề + 1 lần giải độc lập (trừ lần hỏng
cấu trúc/trùng) + các lần gọi của luồng đáp án nhiễu; tối đa 3 lần thử cho mỗi
vị trí và `count` tối đa 20. Nên thử với `count` 2–3 trước.

## 6. Hạn chế

- Kiểm tra toán chỉ dựa vào một lần LLM giải độc lập, không kiểm tra số học
  sâu bằng chương trình.
- Đáp án phi số chỉ so bằng chuỗi đã chuẩn hoá (không phân biệt hoa thường),
  nên có thể từ chối câu đúng nếu LLM diễn đạt khác cụm đáp án sinh ra.
- Bộ gán nhãn embedding chỉ đạt top-1 khoảng 0.51, nên câu hỏi được chấp nhận
  khi dạng đích nằm trong top-3 thay vì chỉ top-1.
