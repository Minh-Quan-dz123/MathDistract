# Kế hoạch phần còn lại

Cập nhật sau khi hợp nhất nhánh `feat/distractor-generation` vào `dev`
(commit `5512092`). Trạng thái: phần sinh đáp án nhiễu của người 1 đã xong và
có kiểm thử; phần xử lý kết quả của người 2 mới có `scoring.py`, còn
`validation.py` và `__main__.py` mới là khung.

## 1. Đang có gì

| Phần | Trạng thái | Bằng chứng |
|---|---|---|
| Gán nhãn dạng bài, nhãn lỗi bằng embedding cục bộ | Xong | `src/math_distractors/labeling/`, `tests/minhquan/` |
| Sinh hướng giải, tiêm một lỗi, tính tiếp, trả `Branch` | Xong | `call_api_and_prompt/`, `tests/hoangtung386/` |
| Chấm điểm `score1`/`score2` và xếp hạng | Xong | `scoring.py`, `tests/minhquan/test_scoring.py` |
| Bảng tỷ lệ và danh mục nhãn | Xong | `scripts/build_stats.py`, `data/` |
| Kiểm thử toàn bộ | 67 test, 1 skip, ~7 giây | `python -m unittest discover -s tests` |
| Định dạng mã | `ruff check .` sạch, 47 tệp đã format | `pyproject.toml` |
| Hợp đồng dữ liệu | Đã chốt bản 1 | `docs/data_contract.md` |
| Lọc, xếp hạng, in kết quả | Xong (T2.1–T2.5) | `validation.py`, `__main__.py`, `tests/minhquan/` |

## 2. Người 2 — phần xử lý kết quả (ưu tiên cao nhất)

Đây là đường găng: chưa có nó thì không chạy được một câu hỏi từ đầu đến cuối.

### T2.1. `validation.py` — lọc nhánh

- Đầu vào: `list[dict]` theo hợp đồng (kết quả `generate_branches`) và đáp án
  đúng `A0`.
- Đầu ra: `(accepted, rejected)`, trong đó mỗi mục `rejected` có `reason` đúng
  bộ mã ở mục 4 của `docs/data_contract.md`.
- Dùng `math_distractors.answers.normalize_answer`/`answers_equal`, không tự
  viết lại phép so sánh.
- Kiểm tra: đủ trường bắt buộc, `error_id` thuộc `applicable_problem_type_ids`
  của dạng bài, `steps[step_index] == wrong_step`, `final_answer` parse được.
- Loại trùng đáp án: giữ nhánh xuất hiện trước, các nhánh sau nhận
  `TRUNG_DAP_AN_KHAC`.
- Xong khi: có test cho `45` = `45.0` = `45,0`, nhánh trùng `A0` bị loại, hai
  nhánh cùng đáp án chỉ giữ một, thiếu trường bị loại chứ không ném lỗi.

### T2.2. `__main__.py` — CLI đầu-cuối

- Đọc đầu vào `{Q, S0, A0}` từ tệp JSON hoặc `stdin`.
- Gọi `build_default_generator()` rồi `generate_branches(payload, generator)`.
- Gọi `validate` rồi `score_and_rank_distractors` với `problem_type_id` lấy từ
  nhánh và `dataset_id` của đầu vào.
- In JSON theo mục 4 của hợp đồng: `ranked`, `rejected`, kèm `input` và
  `problem_type_id`.
- Bắt `LLMConfigError`, `LLMError`, `StatsUnavailableError` và in thông báo
  không chứa API key; mã thoát khác 0 khi lỗi.
- Xong khi: `python -m math_distractors --input cau.json` chạy được với
  generator giả trong test, và in đúng thứ tự `ranked`.

### T2.3. Nối điểm vào cho test

- Cho `__main__` nhận generator qua tham số hoặc biến môi trường để test không
  cần mạng và không cần tải model.
- Xong khi: có một test chạy trọn luồng bằng `FakeLLMClient` + `FakeLabeler`
  của `tests/hoangtung386/fakes.py` (hoặc bản sao trong thư mục test của bạn).

### T2.4. Ghi nhãn dữ liệu giả lập

- `data/maindata/guide.txt` yêu cầu mọi kết quả sinh từ dữ liệu mô phỏng phải
  được ghi rõ là giả lập. Thêm trường vào đầu ra cuối, ví dụ
  `"data_source": "simulated"`.
- Xong khi: trường này có mặt trong output và trong `docs/data_contract.md`.

### T2.5. Kiểm thử riêng

- Tạo `tests/<tên-bạn>/` theo quy ước README, có `__init__.py` thêm `src/` vào
  `sys.path`.
- Tối thiểu: lọc nhánh, thứ tự xếp hạng khi hoà điểm, mã lý do loại, CLI với
  đầu vào thiếu trường.

## 3. Người 1 — phần model (ưu tiên trung bình)

Đã có trong mục 5 của `docs/generation_design.md`, nhắc lại để theo dõi:

- **T1.1. Chọn nhà cung cấp và model LLM.** Chốt model, xác nhận việc gửi đề và
  lời giải ra API bên ngoài. Xong khi có một lần chạy thật ghi lại được.
- **T1.2. Chạy thử khoảng 20 câu** thuộc nhiều dạng bài, ghi lại: số nhánh giữ
  được mỗi câu, số nhánh bị loại theo từng lý do, phân bố `similarity`. Xong khi
  có bảng số liệu trong `docs/`.
- **T1.3. Chốt ngưỡng `similarity`** dựa trên T1.2 (hiện chỉ ghi nhận, không
  lọc).
- **T1.4. Chốt trần chi phí**: số lần gọi LLM cho mỗi câu hiện là
  `1 + Σ(số bước)`, cộng tối đa một lần gọi lại cho mỗi nhánh trùng đáp án.
  Quyết định có gộp một lần gọi cho mỗi hướng giải hay không.
- **T1.5. Lưu phản hồi LLM mẫu** vào `tests/fixtures/` để hai bên test được
  bằng dữ liệu thật mà không gọi mạng.
- **T1.6. Quy ước `final_answer` phi số** (`vô nghiệm`, tập nghiệm, khoảng
  nghiệm) và báo người 2 trước khi chốt.

## 4. Việc chung

- **T0.1. Sửa lỗi in trên Windows.** `python scripts/build_stats.py` ném
  `UnicodeEncodeError` khi console dùng cp1252; nội dung tệp vẫn đúng. Cách sửa:
  in qua `sys.stdout` với UTF-8 hoặc dùng `PYTHONIOENCODING=utf-8`. Xong khi
  chạy được trên PowerShell mặc định.
- **T0.2. CI tối thiểu.** Chạy `ruff check .`, `ruff format --check .` và
  `python -m unittest discover -s tests` cho mỗi push.
- **T0.3. Đánh giá chất lượng.** Lấy 50 nhánh sinh ra, người thật chấm "hợp lý
  như lỗi học sinh" hay không; ghi tỉ lệ chấp nhận. Đây là thước đo duy nhất
  hiện có cho chất lượng đáp án nhiễu.
- **T0.4. Cập nhật README** khi CLI có thật: bỏ ghi chú "CLI chưa được viết"
  trong `AGENTS.md`, thêm ví dụ chạy.

## 5. Thứ tự thực hiện

1. **Mốc A — chạy được một câu:** T2.1 → T2.2 → T2.3. Kết thúc khi một câu hỏi
   chạy từ đầu đến cuối bằng generator giả và in ra `ranked`/`rejected`.
2. **Mốc B — chạy thật:** T1.1 → T2.4 → T1.2. Kết thúc khi có bảng số liệu trên
   20 câu thật.
3. **Mốc C — chốt chất lượng:** T1.3, T1.4, T1.6, T0.3. Kết thúc khi có ngưỡng,
   trần chi phí và tỉ lệ chấp nhận.
4. **Mốc D — ổn định:** T0.1, T0.2, T0.4, T1.5, T2.5.

## 6. Rủi ro đã biết

| Rủi ro | Ảnh hưởng | Cách giảm |
|---|---|---|
| `label_error` lệch với lỗi yêu cầu tiêm → nhánh bị loại | Giảm số đáp án nhiễu, nhất là dạng bài chỉ có 1 lỗi | Ghi log tỉ lệ loại ở T1.2; nếu cao thì nới điều kiện kiểm tra chéo |
| LLM trả `final_answer` trùng `A0` | Người 2 phải loại, mất một nhánh | Đã có một lần gọi lại; theo dõi tần suất ở T1.2 |
| Chi phí gọi LLM tăng theo số bước | Chậm và tốn khi chạy nhiều câu | T1.4 |
| Nhánh "sai" nhưng không thực sự sai (LLM tự sửa) | Đáp án nhiễu vô nghĩa | `validation.py` chỉ kiểm tra được cấu trúc; cần T0.3 |
| Artifact embedding không có trong repo | Người mới clone không chạy được | Ghi rõ phải chạy `build_embeddings.py` trước (đã có trong README) |

## 7. Định nghĩa "xong" cho bản đầu tiên

- `python -m math_distractors --input <tệp>` sinh được danh sách đáp án nhiễu
  đã lọc, chấm điểm và xếp hạng, in JSON kèm nhãn dữ liệu giả lập.
- Mọi nhánh trong `ranked` khác `A0` và khác nhau; mọi nhánh bị loại đều có
  `reason`.
- `ruff check .` và `python -m unittest discover -s tests` sạch.
- Có bảng số liệu chạy thật trên 20 câu và một tỉ lệ chấp nhận do người chấm.
