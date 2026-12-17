#!/usr/bin/env python3
"""Build four derived files from student_error_counts.csv (Python 3.10+).

Outputs topic_error_probabilities.csv, general_error_probabilities.csv,
errors_labels.json and problem_types.json.

Default simulation: each wrong attempt contributes exactly one recorded root
error, and all such errors are represented. For multi-error or incomplete
observations supply --wrong-attempts with actual per-type denominators.
"""

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path

FIELDS = (
    "topic",
    "problem_type",
    "problem_type_id",
    "problem_example",
    "error_description",
    "error_example",
    "error_id",
    "error_count",
)
TOPIC_IDS = {
    "Số thập phân": "SOTHAPPHAN",
    "Vận tốc, chuyển động và thời gian": "CHUYENDONGTHOIGIAN",
    "Lũy thừa": "LUYTHUA",
    "Phân số": "PHANSO",
    "Giá trị tuyệt đối": "GIATRITUYETDOI",
    "Đa thức một biến": "DATHUCMOTBIEN",
    "Phương trình bậc nhất một ẩn": "PHUONGTRINHBACNHAT",
    "Bất phương trình bậc nhất một ẩn": "BATPHUONGTRINHBACNHAT",
    "Hàm số bậc nhất": "HAMSOBACNHAT",
    "Đơn thức và đa thức nhiều biến": "DATHUCNHIEUBIEN",
    "Hằng đẳng thức và phân tích đa thức thành nhân tử": "HANGDANGTHUC",
    "Phân thức đại số": "PHANTHUCDAISO",
    "Phương trình và bài toán lập phương trình": "PHUONGTRINHVABAITOAN",
    "Phương trình bậc hai một ẩn": "PHUONGTRINHBACHAI",
    "Hệ hai phương trình bậc nhất hai ẩn": "HEPHUONGTRINH",
    "Giải bài toán bằng cách lập hệ hai phương trình bậc nhất hai ẩn": (
        "LAPHEPHUONGTRINH"
    ),
    "Phương trình chứa ẩn ở mẫu": "PHUONGTRINHCHUAANOMAU",
    "Căn bậc hai và căn bậc ba": "CANBACHAIVACANBACBA",
    "Hàm số y = ax² (a khác 0)": "HAMSOBACHAI",
}


def normalize(value):
    return unicodedata.normalize("NFC", value.strip())


def topic_id(topic):
    if topic in TOPIC_IDS:
        return TOPIC_IDS[topic]
    text = unicodedata.normalize("NFKD", topic.replace("đ", "d").replace("Đ", "D"))
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != len(fields)
            or set(reader.fieldnames) != set(fields)
        ):
            raise ValueError(f"{path}: cột bắt buộc: {', '.join(fields)}")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: sai số cột")
            yield reader.line_num, {k: normalize(v) for k, v in row.items()}


def count_value(value, context):
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(
            f"{context}: số đếm phải là số nguyên không âm, nhận {value!r}"
        )
    return int(value)


def add_unique(items, item):
    if item not in items:
        items.append(item)


def load_source(path):
    types, errors, pairs, topics = {}, {}, {}, {}
    for line, row in read_csv(path, FIELDS):
        context = f"{path}:{line}"
        if any(not row[k] for k in FIELDS):
            raise ValueError(f"{context}: có trường rỗng")
        p, e = row["problem_type_id"], row["error_id"]
        for label in (p, e):
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", label):
                raise ValueError(f"{context}: mã không hợp lệ {label!r}")
        n = count_value(row["error_count"], context)
        t = row["topic"]
        tid = topic_id(t)
        if not tid or (tid in topics and topics[tid] != t):
            raise ValueError(
                f"{context}: topic_id rỗng hoặc trùng giữa hai chủ đề: {tid}"
            )
        topics[tid] = t
        pt = types.setdefault(
            p,
            dict(
                problem_type_id=p,
                topic_id=tid,
                topic=t,
                name=row["problem_type"],
                description=row["problem_type"],
                examples=[],
            ),
        )
        if (pt["topic"], pt["name"]) != (t, row["problem_type"]):
            raise ValueError(f"{context}: thông tin dạng bài không thống nhất: {p}")
        add_unique(pt["examples"], row["problem_example"])
        err = errors.setdefault(
            e,
            dict(
                error_id=e,
                name=row["error_description"],
                description=row["error_description"],
                applicable_problem_type_ids=[],
                examples=[],
            ),
        )
        if err["description"] != row["error_description"]:
            raise ValueError(f"{context}: mô tả lỗi không thống nhất: {e}")
        add_unique(err["applicable_problem_type_ids"], p)
        # CSV không có bước đúng. Không tự suy diễn từ đề bài hoặc lời giải sai.
        add_unique(
            err["examples"],
            dict(
                problem_type_id=p,
                problem_example=row["problem_example"],
                correct_step=None,
                incorrect_step=row["error_example"],
            ),
        )
        key = (p, e)
        if key in pairs and pairs[key] != n:
            raise ValueError(
                f"{context}: error_count không thống nhất cho {key}: "
                f"{pairs[key]} != {n}"
            )
        pairs[key] = n  # Một cặp chỉ có một số đếm; tuyệt đối không cộng theo ví dụ.
    if not pairs:
        raise ValueError("CSV không có dữ liệu")
    descriptions = {}
    for e, err in errors.items():
        desc = err["description"]
        if desc in descriptions:
            raise ValueError(f"Mô tả trùng giữa {descriptions[desc]} và {e}")
        descriptions[desc] = e
    return types, errors, pairs


def load_denominators(path, types, pairs):
    if path is None:
        # Chỉ hợp lệ như số lượt sai khi mỗi lượt có đúng một lỗi gốc được ghi.
        totals = dict.fromkeys(types, 0)
        for (p, _), n in pairs.items():
            totals[p] += n
        return totals
    totals = {}
    for line, row in read_csv(path, ("problem_type_id", "wrong_attempt_count")):
        p = row["problem_type_id"]
        if p in totals or p not in types:
            raise ValueError(
                f"{path}:{line}: mã dạng bài trùng hoặc không tồn tại: {p}"
            )
        totals[p] = count_value(row["wrong_attempt_count"], f"{path}:{line}")
    if set(totals) != set(types):
        raise ValueError(f"Thiếu mẫu số cho: {sorted(set(types) - set(totals))}")
    for (p, e), n in pairs.items():
        if n > totals[p]:
            raise ValueError(f"{p}/{e}: error_count > wrong_attempt_count")
    return totals


def probability(n, d):
    return f"{n / d:.6f}" if d else ""  # Không xác định khi mẫu số = 0.


def build_probabilities(errors, pairs, totals, dataset_id):
    topic_rows = []
    for (p, e), n in pairs.items():
        d = totals[p]
        topic_rows.append((dataset_id, p, e, n, d, probability(n, d)))
    general_rows = []
    for e, err in errors.items():
        applicable = err["applicable_problem_type_ids"]
        n = sum(pairs[p, e] for p in applicable)
        d = sum(totals[p] for p in applicable)
        general_rows.append((dataset_id, e, n, d, probability(n, d)))
    return topic_rows, general_rows


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(list(values), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def build(input_path, root, dataset_id="THCS_X_GIALAP", wrong_attempts=None):
    types, errors, pairs = load_source(input_path)
    totals = load_denominators(wrong_attempts, types, pairs)
    topic_rows, general_rows = build_probabilities(errors, pairs, totals, dataset_id)
    # Validate and compute all results before writing anything.
    main = root / "data" / "maindata"
    labels = root / "data" / "labels"
    write_csv(
        main / "topic_error_probabilities.csv",
        (
            "dataset_id",
            "problem_type_id",
            "error_id",
            "error_count",
            "wrong_attempt_count",
            "probability",
        ),
        topic_rows,
    )
    write_csv(
        main / "general_error_probabilities.csv",
        ("dataset_id", "error_id", "error_count", "wrong_attempt_count", "probability"),
        general_rows,
    )
    write_json(labels / "errors_labels.json", errors.values())
    write_json(labels / "problem_types.json", types.values())
    return (
        len(types),
        len(errors),
        len(pairs),
        sum(pairs.values()),
        sum(totals.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Thư mục gốc project, mặc định là thư mục cha của scripts/",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="CSV nguồn; mặc định data/maindata/student_error_counts.csv",
    )
    parser.add_argument("--dataset-id", default="THCS_X_GIALAP")
    parser.add_argument(
        "--wrong-attempts",
        type=Path,
        help="CSV mẫu số thực: problem_type_id,wrong_attempt_count",
    )
    args = parser.parse_args()
    source = args.input or args.root / "data" / "maindata" / "student_error_counts.csv"
    try:
        if not args.dataset_id.strip():
            raise ValueError("dataset_id không được rỗng")
        stats = build(source, args.root, args.dataset_id, args.wrong_attempts)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Lỗi: {exc}\n")
    print(
        "Đã build 4 file. Dạng bài: {}; mã lỗi: {}; cặp: {}; tổng lỗi: {}; "
        "tổng mẫu số: {}".format(*stats)
    )
    if args.wrong_attempts is None:
        print(
            "LƯU Ý: mẫu số = tổng lỗi theo dạng bài (giả định đúng một lỗi gốc "
            "mỗi lượt sai, ghi đủ lỗi)."
        )
    else:
        print("Mẫu số lấy từ file --wrong-attempts.")


if __name__ == "__main__":
    main()
