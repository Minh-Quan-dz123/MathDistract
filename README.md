# Cấu trúc thư mục

```text
project_LLM_2/
├── AGENTS.md
├── README.md
├── data/
│   ├── embeddings/                             (3)
│   ├── labels/                                 (2)
│   │   ├── errors_labels.json
│   │   └── problem_types.json
│   ├── maindata/                               (2)
│   │   ├── general_error_probabilities.csv
│   │   ├── student_error_counts.csv
│   │   └── topic_error_probabilities.csv
│   └── raw/
├── scripts/
│   ├── build_embeddings.py                     (3)
│   └── build_stats.py                          (2)
├── src/
│   └── math_distractors/
│       ├── __init__.py
│       ├── __main__.py             (1)
│       ├── models.py               (1)
│       ├── validation.py           (1)
│       ├── call_api_and_prompt/    (1)
│       │   ├── __init__.py
│       │   └── llm.py
│       └── labeling/
│           ├── __init__.py
│           └── label_content.py    (2)
└── tests/
```

## Quy ước thư mục kiểm thử

Khi viết kiểm thử, mỗi thành viên tự tạo một thư mục riêng trong `tests/`, đặt tên thư mục theo người thực hiện và lưu các tệp kiểm thử của mình ở đó. Ví dụ, Minh dùng `tests/minhquan/`.
