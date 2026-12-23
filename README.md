# Cấu trúc thư mục

```text
MathDistract/
├── AGENTS.md
├── README.md
├── pyproject.toml                   (metadata, cấu hình ruff)
├── .editorconfig / .gitattributes   (UTF-8, LF, 4 dấu cách)
├── requirements-embeddings.txt
├── docs/
│   ├── data_contract.md             (hợp đồng dữ liệu giữa hai phần)
│   ├── generation_design.md         (thiết kế phần sinh và tiêm lỗi)
│   ├── question_generation.md       (sinh câu hỏi theo lớp)
│   └── roadmap.md                   (kế hoạch phần còn lại)
├── data/
│   ├── embeddings/                  (artifact embedding, không commit)
│   ├── labels/
│   │   ├── errors_labels.json
│   │   ├── levels.json              (bảng lớp theo chủ đề)
│   │   └── problem_types.json
│   └── maindata/
│       ├── guide.txt                (phạm vi dạng bài, ghi chú thu thập)
│       ├── general_error_probabilities.csv
│       ├── student_error_counts.csv
│       └── topic_error_probabilities.csv
├── scripts/                         (build_stats, build_embeddings, đánh giá)
├── src/
│   └── math_distractors/
│       ├── __main__.py              (CLI, người 2)
│       ├── answers.py               (chuẩn hoá và so sánh đáp án, dùng chung)
│       ├── models.py                (Q, S, Method, Branch)
│       ├── text.py                  (chuẩn hoá bước giải)
│       ├── scoring.py               (score1, score2, xếp hạng; người 2)
│       ├── validation.py            (lọc đáp án; người 2)
│       ├── call_api_and_prompt/     (phần sinh; người 1)
│       │   ├── pipeline.py          (generate_branches, build_default_generator)
│       │   ├── generate.py          (DistractorGenerator, bước B1–B7)
│       │   ├── filters.py           (lọc hướng giải, loại nhánh trùng)
│       │   ├── parsing.py           (kiểm tra JSON từ LLM)
│       │   ├── prompts.py
│       │   ├── llm.py               (client LLM tương thích OpenAI)
│       │   ├── labeler.py           (gán nhãn embedding, dùng chung encoder)
│       │   └── catalog.py           (đọc errors_labels.json)
│       ├── question_generation/     (sinh câu hỏi theo lớp, lệnh generate)
│       │   ├── levels.py            (bảng lớp, lọc dạng bài)
│       │   ├── prompts.py
│       │   ├── parsing.py
│       │   ├── generator.py         (các bước G1–G4)
│       │   └── pipeline.py          (ghép luồng đáp án nhiễu)
│       ├── web/                     (giao diện web cục bộ)
│       │   ├── service.py           (WebService, validate, lock, cache)
│       │   ├── app.py               (Flask app, route, xử lý lỗi JSON)
│       │   ├── __main__.py          (python -m math_distractors.web)
│       │   ├── templates/           (index.html)
│       │   └── static/              (styles.css, app.js)
│       └── labeling/                (gán nhãn embedding cục bộ)
└── tests/                           (mỗi thành viên một thư mục)
```

## Sinh đáp án nhiễu

Thiết kế chi tiết nằm ở [`docs/generation_design.md`](docs/generation_design.md).
Cấu hình LLM qua biến môi trường hoặc tệp `.env` ở gốc repo (API key không được
ghi vào code hay log; `.env` đã nằm trong `.gitignore`). Khi chạy CLI, tệp
`.env` được nạp tự động nếu có; biến môi trường đã đặt sẵn được ưu tiên hơn:

```sh
# .env
MATHDISTRACT_LLM_API_KEY=...
MATHDISTRACT_LLM_MODEL=...
MATHDISTRACT_LLM_BASE_URL=https://api.openai.com/v1   # tuỳ chọn
```

Hoặc đặt biến môi trường trực tiếp:

```sh
export MATHDISTRACT_LLM_API_KEY=...
export MATHDISTRACT_LLM_MODEL=...
export MATHDISTRACT_LLM_BASE_URL=https://api.openai.com/v1   # tuỳ chọn
```

```python
from math_distractors.call_api_and_prompt import (
    build_default_generator,
    generate_branches,
)

generator = build_default_generator()
branches = generate_branches(
    {
        "question": "Giải phương trình 2x + 3 = 11.",
        "solution": ["2x + 3 = 11", "2x = 11 - 3", "2x = 8", "x = 4"],
        "answer": "4",
    },
    generator,
)
```

Lệnh trên gửi đề và lời giải tới nhà cung cấp LLM và cần artifact trong
`data/embeddings/` (xem phần gán nhãn bên dưới).

## Chạy CLI

CLI `python -m math_distractors` đọc một tệp JSON đầu vào (hoặc `stdin` khi
không có `--input`), sinh nhánh sai, lọc, chấm điểm và xếp hạng, rồi in JSON
kết quả có nhãn `"data_source": "simulated"`.

Cần làm trước khi chạy:

1. Tạo artifact embedding: `python scripts/build_embeddings.py --device auto`.
2. Điền `MATHDISTRACT_LLM_API_KEY`, `MATHDISTRACT_LLM_MODEL` (và
   `MATHDISTRACT_LLM_BASE_URL` nếu không dùng OpenAI) vào tệp `.env` ở gốc repo
   hoặc đặt biến môi trường (xem phần trên).

Ví dụ tệp `cau.json`:

```json
{
  "question": "Giải phương trình 2x + 3 = 11.",
  "solution": ["2x + 3 = 11", "2x = 11 - 3", "2x = 8", "x = 4"],
  "answer": "4"
}
```

```sh
python -m math_distractors --input cau.json
```

Tùy chọn: `--max-methods` (mặc định 2), `--indent` (mặc định 2). Mã thoát:
`0` thành công, `1` lỗi LLM, `2` đầu vào/cấu hình sai, `3` thiếu bảng thống kê.

### Sinh câu hỏi mới theo lớp

Lệnh `generate` sinh câu hỏi mới bằng LLM theo lớp (chỉ `level` là bắt buộc),
kiểm tra câu hỏi rồi chạy luồng đáp án nhiễu cho từng câu:

```sh
python -m math_distractors generate --input yeucau.json
```

Ví dụ `yeucau.json`:

```json
{"level": 8, "problem_type_id": "GIAIPHUONGTRINHDANGAXB0", "count": 1}
```

Trường tuỳ chọn: `topic_id`, `problem_type_id`, `count` (1–20, mặc định 1),
`difficulty` (`NHAN_BIET`, `THONG_HIEU`, `VAN_DUNG`; mặc định `THONG_HIEU`),
`seed`. Kết quả JSON có `"mode": "generate"`, danh sách `questions` (mỗi câu
kèm `ranked`, `rejected`, nhãn `"data_source": "simulated"`) và `failed`.
Bảng lớp theo chủ đề nằm ở `data/labels/levels.json`; chi tiết request,
response, các bước kiểm tra G1–G4 và mã lỗi ở
[`docs/question_generation.md`](docs/question_generation.md).

## Giao diện web cục bộ

Chạy giao diện web cục bộ (Flask là extra tuỳ chọn):

```sh
python -m pip install -e ".[web]"
python -m math_distractors.web
```

Mở `http://127.0.0.1:8000`. Giao diện có hai chế độ: nhập đề có sẵn để sinh đáp
án nhiễu, và sinh đề theo lớp 5–9 rồi sinh đáp án nhiễu. Kết quả hiển thị dạng
bảng, có nút sao chép và tải JSON. Tuỳ chọn: `--host`, `--port` (mặc định
8000), `--max-methods` (mặc định 2). Chỉ dùng cục bộ. Chi tiết API, mã lỗi và
giới hạn ở [`docs/web_ui.md`](docs/web_ui.md).

## Quy ước mã nguồn

Mã Python theo PEP 8, kiểm tra và định dạng bằng `ruff` với cấu hình trong
`pyproject.toml` (dòng tối đa 88 ký tự, sắp xếp import, cú pháp Python 3.13):

```sh
ruff format .
ruff check .
```

## Hợp đồng dữ liệu giữa hai phần

Người làm phần model (`models.py`, `call_api_and_prompt/`) và người làm phần xử
lý kết quả (`validation.py`, `__main__.py`, `scoring.py`) phải bám đúng một
hợp đồng dữ liệu: người trước trả về danh sách nhánh sai `Branch` (gồm
`steps`, `correct_step`, `wrong_step`, `final_answer`, `error_id`), người sau
lọc, chấm điểm, xếp hạng và in kết quả.

Đọc [`docs/data_contract.md`](docs/data_contract.md) trước khi viết code: tài
liệu đó chốt trường dữ liệu, ràng buộc (không cascade, mỗi nhánh một `error_id`,
đáp án trùng đáp án đúng thì loại), mã lý do loại và quy tắc so sánh `45` với
`45.0`.

## Quy ước thư mục kiểm thử

Khi viết kiểm thử, mỗi thành viên tự tạo một thư mục riêng trong `tests/`, đặt tên thư mục theo người thực hiện và lưu các tệp kiểm thử của mình ở đó. Ví dụ, Minh dùng `tests/minhquan/`.

## Gán nhãn bằng embedding cục bộ

Model mặc định là
[`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)
tại revision
`614241f622f53c4eeff9890bdc4f31cfecc418b3` (~0,1 tỷ tham số, 384 chiều,
hỗ trợ tiếng Việt, license MIT), phù hợp với cấu hình 16 GB RAM / 4 GB VRAM;
chạy CPU khi không có CUDA. Script dùng tiền tố `passage: ` cho catalog và `query: ` cho
nội dung mới theo hướng dẫn của model. Model chạy bằng Sentence Transformers
trên CUDA nếu có, nếu không thì dùng CPU. Lần đầu cần tải model weights về máy;
catalog và nội dung truy vấn không được gửi tới dịch vụ embedding hay API.

Cài các dependency tùy chọn rồi tạo artifact:

```sh
python -m pip install -r requirements-embeddings.txt
python scripts/build_embeddings.py --device auto
```

`data/embeddings/` chứa `problem_type_definitions.npy`,
`problem_type_examples.npy`, `errors.npy` và `manifest.json`. Mỗi vector định
nghĩa/ví dụ được gắn với ID dạng bài; mỗi vector lỗi được gắn với mã lỗi và các
dạng bài áp dụng. Manifest lưu hash catalog, fingerprint tiền xử lý và
ID/revision model. Lần chạy sau chỉ tái sử dụng artifact khi mọi fingerprint
và checksum còn khớp; artifact thiếu, hỏng hoặc cũ sẽ báo lỗi. Sau khi chủ động
thay catalog hoặc phiên bản
tiền xử lý/model, tạo lại bằng `python scripts/build_embeddings.py --force`.
Có thể thêm `--local-files-only` để cấm tải model và chỉ dùng bản đã có trong
cache Hugging Face.

API `math_distractors.labeling.label_problem_type(question)` và
`label_error(incorrect_step, context="", problem_type_id=None)` trả về
`LabelMatch(label_id, similarity)`. Hàm gán lỗi chỉ xét các ID trong
`applicable_problem_type_ids` khi đã biết `problem_type_id`; luôn chọn top-1
không đặt ngưỡng từ chối. Gán dạng bài dùng vector riêng cho phần định nghĩa
và mỗi ví dụ; mặc định gộp cân bằng definition và trung bình top-3 ví dụ,
có thể so sánh với `aggregation="max"`. Chạy
`python scripts/evaluate_problem_type_retrieval.py` để đánh giá leave-one-out
so với baseline trước đó. Cách tính điểm xác suất và xếp hạng distractor được
mô tả trong `src/math_distractors/README.md`.
Cross-encoder gán nhãn dạng bài là tùy chọn, chỉ dùng cục bộ và cần tải trọng
số rõ ràng bằng `python scripts/download_cross_encoder.py`; xem cách đánh giá
ứng viên và reranker trong `scripts/README.md`.

Kiểm thử mặc định không tải model:

```sh
python -m unittest discover -s tests
```

Sau khi đã tải model bằng `build_embeddings.py`, có thể chạy smoke test cục bộ
không truy cập mạng trong PowerShell:

```powershell
$env:MATHDISTRACT_REAL_MODEL_SMOKE = "1"
python -m unittest discover -s tests -p test_real_embedding_smoke.py -v
```
