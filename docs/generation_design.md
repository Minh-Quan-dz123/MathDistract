# Phần sinh bước giải, tiêm lỗi và sinh đáp án nhiễu

Tài liệu này mô tả phần của người 1 trong `docs/data_contract.md` theo đúng mã
nguồn hiện tại: nhận `{Q, S0, A0}`, sinh các hướng giải, tiêm đúng một lỗi vào
một bước, tính tiếp trên giá trị sai và trả về danh sách `Branch`. Lọc, chấm
điểm và xếp hạng thuộc người 2.

## 1. Cơ sở thiết kế

Các đặc điểm của dữ liệu và mã gán nhãn quyết định cách làm:

1. **Mỗi dạng bài chỉ có 1 đến 5 lỗi áp dụng được.** Trên 198 dạng bài: 72 dạng
   có 1 lỗi, 98 dạng có 2, 22 dạng có 3, 5 dạng có 4, 1 dạng có 5. Với dạng chỉ
   có 1 lỗi, `label_error` luôn trả về lỗi đó, nên gán nhãn sau khi tiêm tự do
   không kiểm tra được gì. Vì vậy bộ sinh **tiêm có chủ đích**: gửi danh sách
   lỗi hợp lệ cho LLM, rồi dùng `label_error` để kiểm tra chéo.
2. **`label_error` tải lại model ở mỗi lần gọi** nếu không truyền `encoder`.
   `EmbeddingLabeler` tạo encoder một lần và dùng lại.
3. **Ví dụ lỗi trong catalog thường là câu mô tả** ("Nhân 100 thay vì 1000,
   được 408 m."). Bước sai trần như `2x = 14` khớp embedding kém, nên chuỗi gửi
   vào `label_error` là `"<mô tả lỗi>. <bước sai>"`.

## 2. Luồng xử lý

```text
{Q, S0, A0}
  ├─ B1. labeler.problem_type(Q)                → problem_type_id
  ├─ B2. LLM sinh tối đa k hướng giải khác      → [S0, S1, ..., Sk]
  ├─ B3. filters.filter_methods                 → methods
  └─ với mỗi method i, mỗi bước j không chép lại đề:
       ├─ B4. lỗi ứng viên = lỗi áp dụng cho problem_type_id
       ├─ B5. LLM tiêm từng lỗi vào bước j, tính tiếp các bước sau
       ├─ B6. labeler.error("<mô tả>. <bước sai>") → error_id, similarity
       └─ B7. ghép Branch
  └─ filters.deduplicate_branches               → list[Branch] cho người 2
```

### B1. Gán nhãn dạng bài

Một lần cho mỗi câu hỏi. Kết quả quyết định lỗi ứng viên ở B4 và
`problem_type_id` của mọi `Branch`. Nếu `Q.problem_type_id` đã được gán sẵn thì
bỏ qua bước này.

### B2. Sinh hướng giải khác

Một lần gọi LLM với `Q`, `S0`, `A0`, nhiệt độ 0.7, tối đa `max_methods` hướng
(mặc định 2). Mỗi hướng gồm `strategy`, `steps`, `final_answer`. Prompt cấm gộp
hay tách bước của `S0` và cấm chỉ đổi cách viết. `S0` luôn là
`method_index = 0`; các hướng giữ lại được đánh số liên tiếp từ 1.

### B3. Lọc hướng giải

Theo thứ tự, mỗi hướng bị loại khi:

1. đáp án khác `A0` theo quy tắc mục 5 của hợp đồng;
2. dãy bước chuẩn hoá là dãy con của một hướng đã giữ, hoặc ngược lại (gộp hay
   tách bước, kể cả trường hợp chỉ đổi khoảng trắng);
3. `strategy` trùng một hướng đã giữ sau khi chuẩn hoá chữ.

Chuẩn hoá bước (`text.normalize_step`): chữ thường, bỏ khoảng trắng, `−` → `-`,
`×`/`·` → `*`, `:`/`÷` → `/`, dấu phẩy thập phân → dấu chấm. Phần tử JSON sai
dạng bị bỏ. Mọi hướng bị loại được ghi log mức `INFO` kèm lý do.

### B4. Chọn bước và lỗi

- Bỏ bước chỉ chép lại đề (`text.is_restatement`): bước có toán tử và xuất hiện
  nguyên văn trong đề sau chuẩn hoá. Bước chỉ có giá trị như `4` không bao giờ
  bị coi là chép đề.
- Lỗi ứng viên: mọi lỗi có `problem_type_id` trong
  `applicable_problem_type_ids`, kèm `name` và tối đa 2 `incorrect_step` mẫu.
  Mẫu cùng dạng bài được ưu tiên.
- Một lần gọi LLM cho mỗi bước, gửi cả danh sách lỗi. Số lần gọi cho một câu
  hỏi là `1 + Σ(số bước ứng viên của từng hướng)`, cộng tối đa một lần gọi lại
  cho mỗi nhánh ở B7.

### B5. Tiêm lỗi và tính tiếp

LLM trả về, nhiệt độ 0.3:

```json
{
  "injections": [
    {
      "error_id": "CHUYENVEKHONGDOIDAU",
      "error_description": "Chuyển 3 sang vế phải nhưng giữ dấu cộng",
      "wrong_step": "2x = 11 + 3",
      "following_steps": ["2x = 14", "x = 7"],
      "final_answer": "7"
    }
  ]
}
```

Prompt yêu cầu chỉ bước `j` sai, sai đúng kiểu `error_id`, các bước sau tính
đúng trên giá trị sai và `final_answer` chỉ ghi giá trị. Code tự ghép
`steps = steps_dung[:j] + [wrong_step] + following_steps`, nên phần trước bước
`j` không thể bị đổi.

Phần tử bị bỏ khi: thiếu trường hoặc sai kiểu, `final_answer` rỗng, `error_id`
ngoài danh sách ứng viên, hoặc `wrong_step` trùng bước đúng sau chuẩn hoá.

### B6. Gán nhãn và kiểm tra chéo

`error_id` của `Branch` là kết quả `label_error`. Nếu kết quả khác lỗi đã yêu
cầu tiêm, nhánh bị loại và ghi log, nên `error_id` luôn bằng lỗi được yêu cầu.
Chưa đặt ngưỡng `similarity`; giá trị được ghi vào `Branch` để chọn ngưỡng sau.

### B7. Đáp án trùng `A0` và nhánh trùng

- Nếu `final_answer` trùng `A0`, gọi lại LLM đúng một lần cho lỗi đó kèm câu
  trả lời trước. Lần gọi lại dùng được thì thay thế; nếu không, giữ nhánh cũ để
  người 2 ghi vào `rejected` với mã `TRUNG_DAP_AN_DUNG`.
- Nhánh cùng `method_index` và cùng `steps` sau chuẩn hoá chỉ giữ nhánh đầu.

### Lỗi khi gọi LLM

`OpenAICompatibleClient` thử lại tối đa 2 lần, có backoff, khi gặp HTTP
408/409/429/5xx, lỗi mạng hoặc JSON không hợp lệ. Lỗi còn lại sau đó, và lỗi
không nên thử lại như HTTP 401, được ném ra dưới dạng `LLMError` và dừng xử lý
câu hỏi. Chỉ phần tử JSON sai dạng mới bị bỏ qua.

## 3. Mã nguồn

| Tệp | Nội dung |
|---|---|
| `models.py` | `Q`, `S`, `Method`, `Branch`; `Branch.to_dict()` theo hợp đồng |
| `answers.py` | `normalize_answer`, `answers_equal` (mục 5 hợp đồng, dùng chung) |
| `text.py` | chuẩn hoá bước, `is_subsequence`, `is_restatement` |
| `call_api_and_prompt/pipeline.py` | `generate_branches`, `build_default_generator` |
| `call_api_and_prompt/generate.py` | `DistractorGenerator` (B1–B7) |
| `call_api_and_prompt/filters.py` | `filter_methods`, `deduplicate_branches` |
| `call_api_and_prompt/parsing.py` | kiểm tra phần tử JSON từ LLM |
| `call_api_and_prompt/prompts.py` | prompt tiếng Việt có ví dụ mẫu |
| `call_api_and_prompt/llm.py` | `LLMClient`, `OpenAICompatibleClient` |
| `call_api_and_prompt/labeler.py` | `Labeler`, `EmbeddingLabeler` |
| `call_api_and_prompt/catalog.py` | `load_error_catalog` |

`Q` và `S` chỉ giữ dữ liệu và điều phối. LLM, labeler và catalog lỗi được
truyền vào `DistractorGenerator`, nên kiểm thử thay bằng bản giả.

Cách dùng cho `__main__.py` của người 2:

```python
from math_distractors.call_api_and_prompt import (
    build_default_generator,
    generate_branches,
)

generator = build_default_generator()
records = generate_branches(payload, generator)  # list[dict] theo hợp đồng
```

`build_default_generator` đọc `MATHDISTRACT_LLM_API_KEY`,
`MATHDISTRACT_LLM_MODEL` và `MATHDISTRACT_LLM_BASE_URL` (tuỳ chọn, mặc định
`https://api.openai.com/v1`), và cần artifact trong `data/embeddings/`. Đề và
lời giải được gửi tới nhà cung cấp LLM; phần gán nhãn chạy cục bộ.

## 4. Kiểm thử

`tests/hoangtung386/` dùng `FakeLLMClient`, `FakeLabeler` và client HTTP giả,
không gọi mạng và không tải model:

- `test_answers_and_text.py`: `45` = `45.0` = `45,0`, `1/2` = `0.5`, chuẩn hoá
  bước, dãy con, bước chép đề;
- `test_models.py`: thứ tự trường của `Branch.to_dict()`, kiểm tra đầu vào `Q`;
- `test_method_filter.py`: loại hướng gộp, tách bước, sai đáp án, trùng
  `strategy`; giới hạn `max_methods`;
- `test_injection.py`: nhánh `2x + 3 = 11` → `x = 7`, bỏ phần tử không hợp lệ,
  loại khi nhãn lệch, gọi lại một lần khi trùng `A0`, toàn luồng và loại nhánh
  trùng;
- `test_prompts.py`: nội dung prompt và thứ tự ví dụ lỗi;
- `test_llm_client.py`: thử lại khi gặp 429/503 và lỗi mạng, không thử lại khi
  gặp 401, thông báo lỗi không chứa API key;
- `test_pipeline.py`, `test_embedding_labeler.py`: đầu vào hợp đồng, catalog
  thật, labeler với artifact tạm.

## 5. Việc còn lại

- Chọn nhà cung cấp và model LLM, và xác nhận việc gửi đề ra API bên ngoài.
- Chạy thật trên khoảng 20 câu thuộc nhiều dạng bài, xem log nhánh bị loại và
  phân bố `similarity`, rồi chỉnh prompt và chốt ngưỡng.
- Thống nhất với người 2 cách viết `final_answer` cho nghiệm không phải số
  (`vô nghiệm`, tập nghiệm, khoảng nghiệm, cặp nghiệm của hệ).
- Chốt giới hạn số lần gọi LLM cho mỗi câu hỏi. Nếu chi phí cao, có thể gộp
  thành một lần gọi cho mỗi hướng giải, đổi lại LLM dễ dồn lỗi vào vài bước.
