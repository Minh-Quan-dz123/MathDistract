# Hợp đồng dữ liệu: sinh đáp án nhiễu ↔ xử lý kết quả

Tài liệu này chốt ranh giới dữ liệu giữa hai phần của hệ thống. Ai đọc xong
phần này phải biết chính xác mình nhận gì, phải trả gì, và không được làm gì.

- **Người 1 (phần model):** `src/math_distractors/models.py`,
  `src/math_distractors/call_api_and_prompt/llm.py`, prompt. Sinh các hướng
  giải, tiêm lỗi, gán nhãn lỗi.
- **Người 2 (phần kết quả):** `src/math_distractors/validation.py`,
  `src/math_distractors/__main__.py`, `src/math_distractors/scoring.py`.
  Kiểm tra, lọc, chấm điểm, xếp hạng, in kết quả.

Ranh giới:

| Việc | Người 1 | Người 2 |
|---|---|---|
| Sinh hướng giải khác nhau | ✅ | ❌ |
| Loại hướng giải trùng nhau | ✅ | ❌ |
| Tiêm lỗi vào một bước | ✅ | ❌ |
| Gán `error_id` cho bước sai | ✅ | ❌ |
| Sửa nội dung bước giải | ✅ | ❌ |
| Lọc đáp án không hợp lệ | ❌ | ✅ |
| Loại đáp án trùng nhau / trùng `A0` | ❌ | ✅ |
| Tính `score1`, `score2` | ❌ | ✅ |
| Xếp hạng và in kết quả | ❌ | ✅ |
| Chọn ngưỡng `similarity` của labeler | ✅ | ❌ |

## 1. Đầu vào của toàn hệ thống

```json
{
  "question": "Giải phương trình 2x + 3 = 11.",
  "solution": ["2x + 3 = 11", "2x = 11 - 3", "2x = 8", "x = 4"],
  "answer": "4"
}
```

| Trường | Kiểu | Bắt buộc | Ghi chú |
|---|---|---|---|
| `question` | `str` | ✅ | Nội dung đề (`Q`) |
| `solution` | `list[str]` | ✅ | Lời giải mẫu `S0`, mỗi phần tử là một bước |
| `answer` | `str` | ✅ | Đáp án mẫu `A0` |
| `dataset_id` | `str` | ❌ | Mặc định `THCS_X_GIALAP` |

## 2. Người 1 trả về: danh sách nhánh sai (`Branch`)

Mỗi nhánh là **một đáp án sai tiềm năng**: đúng một bước bị tiêm lỗi, các bước
sau tính tiếp trên giá trị đã sai.

```json
{
  "contract_version": 1,
  "problem_type_id": "GIAIPHUONGTRINHDANGAXB0",
  "method_index": 0,
  "step_index": 1,
  "steps": ["2x + 3 = 11", "2x = 11 + 3", "2x = 14", "x = 7"],
  "correct_step": "2x = 11 - 3",
  "wrong_step": "2x = 11 + 3",
  "final_answer": "7",
  "error_id": "CHUYENVEKHONGDOIDAU",
  "similarity": 0.71
}
```

| Trường | Kiểu | Bắt buộc | Ý nghĩa |
|---|---|---|---|
| `contract_version` | `int` | ✅ | Hiện là `1` |
| `problem_type_id` | `str` | ✅ | Kết quả `label_problem_type(question)` |
| `method_index` | `int ≥ 0` | ✅ | Hướng giải thứ mấy; `0` là `S0` |
| `step_index` | `int ≥ 0` | ✅ | Vị trí bước bị tiêm lỗi trong luồng gốc, 0-based |
| `steps` | `list[str]` | ✅ | Toàn bộ luồng **sau khi** tiêm, giữ nguyên thứ tự |
| `correct_step` | `str` | ✅ | Nội dung bước đúng ban đầu, dùng để truy vết |
| `wrong_step` | `str` | ✅ | Nội dung bước sau khi tiêm; phải xuất hiện trong `steps` |
| `final_answer` | `str` | ✅ | Đáp án cuối của luồng sai, dạng máy đọc được |
| `error_id` | `str` | ✅ | Kết quả `label_error("<mô tả lỗi>. <wrong_step>", context=question, problem_type_id=...)`, phải nằm trong `applicable_problem_type_ids` và trùng lỗi được yêu cầu tiêm |
| `similarity` | `float 0..1` | ❌ | Điểm của `label_error`, chỉ để ghi log và truy vết |

Nhánh trùng hướng giải (cùng `method_index` và cùng `steps`) do người 1 tự loại
trước khi trả về.

## 3. Ràng buộc đã chốt

1. **Không cascade.** Mỗi luồng giải chỉ có đúng một lỗi. Không tiêm lỗi thứ hai
   lên luồng đã sai. Vì vậy cây lỗi sâu một tầng: `Q → hướng giải → bước đúng →
   một nhánh sai`.
2. **Một đáp án sai ↔ đúng một `error_id`.** Không cần chọn "lỗi đại diện".
3. **Các bước sau bước sai phải tính tiếp trên giá trị đã sai**, không được sửa
   lại cho ra đáp án đúng.
4. **`final_answer` phải parse được** bằng quy tắc ở mục 5. Người 1 trả về chuỗi,
   người 2 chuẩn hoá và so sánh.
5. **`final_answer` trùng `A0` → người 2 loại.** Kể cả khi khác dạng biểu diễn
   (`45`, `45.0`, `45,0`).
6. **Ngưỡng `similarity` do người 1 quyết định.** Người 2 chỉ ghi nhận giá trị,
   không tự đặt ngưỡng và không loại nhánh vì `similarity` thấp.
7. **Hai loại dedupe là hai việc khác nhau:** trùng hướng giải (người 1), trùng
   đáp án (người 2).

## 4. Người 2 trả về: kết quả cuối

```json
{
  "contract_version": 1,
  "input": {
    "question": "...",
    "solution": ["..."],
    "answer": "4",
    "dataset_id": "THCS_X_GIALAP"
  },
  "problem_type_id": "GIAIPHUONGTRINHDANGAXB0",
  "dataset_id": "THCS_X_GIALAP",
  "data_source": "simulated",
  "ranked": [
    {
      "rank": 1,
      "final_answer": "7",
      "error_id": "CHUYENVEKHONGDOIDAU",
      "score1": 0.184,
      "score2": 0.093,
      "correct_step": "2x = 11 - 3",
      "wrong_step": "2x = 11 + 3",
      "steps": ["2x + 3 = 11", "2x = 11 + 3", "2x = 14", "x = 7"],
      "method_index": 0,
      "step_index": 1
    }
  ],
  "rejected": [
    {
      "final_answer": "4",
      "error_id": "SAIQUYTACDAU",
      "reason": "TRUNG_DAP_AN_DUNG"
    }
  ]
}
```

- `data_source` luôn là `"simulated"`: dữ liệu sinh ra từ bảng thống kê mô
  phỏng, phải được ghi nhãn rõ theo `data/maindata/guide.txt` (mục 4 của hợp
  đồ này; thêm trường tuỳ chọn nên không tăng `contract_version`).
- `input` chép lại đúng `question`, `solution`, `answer` của đầu vào và
  `dataset_id` sau khi điền mặc định.
- `ranked` xếp theo `score1` giảm dần, rồi `score2` giảm dần, hoà thì giữ nguyên
  thứ tự đầu vào (đúng như `scoring.rank_distractors`). Mỗi mục còn có
  `steps`, `method_index`, `step_index` để truy vết nhánh sinh ra đáp án.
- `rejected` giữ lại để debug prompt của người 1, không được bỏ im lặng; mỗi
  mục chỉ có đúng ba trường `final_answer`, `error_id`, `reason`.

Mã lý do loại (chữ hoa, không dấu, theo quy ước mã nhãn của dự án):

| Mã | Nghĩa |
|---|---|
| `TRUNG_DAP_AN_DUNG` | `final_answer` bằng `A0` sau khi chuẩn hoá |
| `TRUNG_DAP_AN_KHAC` | Trùng đáp án của một nhánh khác; chỉ giữ nhánh xuất hiện trước |
| `KHONG_PARSE_DUOC` | `final_answer` rỗng hoặc không phân tích được |
| `BUOC_KHONG_NHAT_QUAN` | `step_index` vượt quá độ dài `steps`, hoặc `steps[step_index]` khác `wrong_step` sau khi chuẩn hoá khoảng trắng hai đầu; chưa kiểm tra số học sâu hơn |
| `THIEU_TRUONG` | Thiếu trường bắt buộc trong `Branch`, hoặc trường bắt buộc sai kiểu (ví dụ `steps` không phải danh sách chuỗi, `step_index` không phải số nguyên, `step_index` âm, chuỗi rỗng) |
| `LOI_KHONG_AP_DUNG` | `error_id` không nằm trong `applicable_problem_type_ids` của dạng bài, hoặc `problem_type_id` của nhánh khác dạng bài đang xét |
| `SAI_PHIEN_BAN` | `contract_version` khác `1` hoặc không phải số nguyên |

## 5. Quy tắc chuẩn hoá và so sánh đáp án

Chuẩn hoá trước khi so sánh, theo thứ tự:

1. Bỏ khoảng trắng thừa ở hai đầu và bên trong.
2. Đổi dấu phẩy thập phân kiểu Việt Nam thành dấu chấm: `45,5` → `45.5`
   (chỉ khi chuỗi không còn dấu chấm nào khác).
3. Thử đọc thành số hữu tỉ; nếu được, so sánh theo giá trị số.
4. Nếu không đọc được thành số, so sánh chuỗi đã chuẩn hoá, không phân biệt hoa
   thường.

Ví dụ coi là **bằng nhau**: `45` = `45.0` = `45,0` = `45.00`, `1/2` = `0.5`.

Cài đặt dùng chung: `math_distractors.answers.normalize_answer` và
`answers_equal`. Cả hai phần import từ đó, không tự viết lại.

Đáp án không phải số (ví dụ `vô nghiệm`, `vô số nghiệm`, nghiệm dạng tập hợp)
được so sánh theo chuỗi đã chuẩn hoá ở bước 4; cần thống nhất cách viết với
người 1 khi gặp dạng bài này.

Ở bản này, `validation.py` chỉ kiểm tra cấu trúc và việc `steps[step_index]`
khớp `wrong_step` sau khi chuẩn hoá khoảng trắng hai đầu; không kiểm tra số
học sâu hơn giữa các bước.

## 6. Phiên bản

Tăng `contract_version` khi đổi tên, xoá, đổi kiểu hoặc đổi ngữ nghĩa một
trường bắt buộc. Thêm trường tuỳ chọn thì không cần tăng, nhưng phải ghi vào
tài liệu này và báo người kia.

## 7. Điểm còn để ngỏ

- Ngưỡng `similarity` của `label_error` (người 1 quyết định).
- Cách biểu diễn `final_answer` cho nghiệm không phải số (mục 5).

## 8. Chế độ sinh câu hỏi theo lớp (bổ sung)

Lệnh `python -m math_distractors generate --input yeucau.json` là phần bổ
sung, không đổi hợp đồng `--input` cũ; `contract_version` vẫn là `1`.

- Request chỉ bắt buộc `level` (5–9); trường tuỳ chọn `count` (1–20),
  `topic_id`, `problem_type_id`, `difficulty`, `seed`. Trường lạ hoặc sai kiểu
  là lỗi đầu vào. Bảng lớp nằm ở `data/labels/levels.json`.
- Response có `mode` bằng `"generate"`, `level`, `difficulty`, danh sách
  `questions` (mỗi câu có `question`, `solution`, `answer`, `problem_type_id`,
  `topic_id`, `level`, `difficulty`, `data_source` bằng `"simulated"`,
  `verification` gồm `answer_check`, `type_rank`, `attempts`, cùng `ranked`
  và `rejected` theo đúng hợp đồng của `--input`) và danh sách `failed`.
- Mã lý do trong `failed`: `KHONG_PARSE_DUOC`, `TRUNG_CAU_HOI`,
  `DAP_AN_KHONG_NHAT_QUAN`, `SAI_DANG_BAI`.
- Chi tiết request, response, bảng lớp và các bước kiểm tra G1–G4 ở
  [`docs/question_generation.md`](question_generation.md).
