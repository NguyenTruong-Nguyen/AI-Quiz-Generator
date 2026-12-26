"""Tạo phiếu chấm từ quiz hoàn chỉnh và tổng hợp điểm hai người đánh giá.
make:    python training/human_eval.py make tai_lieu.pdf [...]
summary: python training/human_eval.py summary rater1.csv rater2.csv
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

CRITERIA = ["correctness", "relevance", "clarity", "answerability", "distractor_quality"]


def kappa(a, b):
    """Cohen's kappa không trọng số; None khi không xác định."""
    if not a or len(a) != len(b):
        raise ValueError("cần hai dãy điểm cùng độ dài, khác rỗng")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / n ** 2
    return None if pe == 1 else (po - pe) / (1 - pe)


def index(rows):
    out = {}
    for line, row in enumerate(rows, 2):
        missing = [c for c in ["id", *CRITERIA] if c not in row]
        if missing:
            raise ValueError(f"CSV thiếu cột {missing}")
        key = (row["id"] or "").strip()
        if not key or key in out:
            raise ValueError(f"dòng {line}: ID thiếu hoặc trùng")
        for c in CRITERIA:
            value = (row[c] or "").strip()
            if value not in ("", "1", "2", "3"):
                raise ValueError(f"dòng {line}, {c}: điểm phải là 1, 2 hoặc 3")
        out[key] = row
    return out


def summarize(first, second):
    x, y = index(first), index(second)
    common = x.keys() & y.keys()
    if not common:
        raise ValueError("hai file không có ID chung")
    out = {}
    for c in CRITERIA:
        pairs = [(int(x[k][c]), int(y[k][c])) for k in sorted(common)
                 if (x[k][c] or "").strip() and (y[k][c] or "").strip()]
        if not pairs:
            out[c] = {"n": 0, "mean": None, "kappa": None}
            continue
        a, b = zip(*pairs)
        out[c] = {"n": len(a), "mean": sum(a + b) / (2 * len(a)),
                  "mean_rater1": sum(a) / len(a), "mean_rater2": sum(b) / len(b),
                  "agreement": sum(p == q for p, q in pairs) / len(a), "kappa": kappa(a, b)}
    return out


def make(files):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
    from app.document import extract_text
    from app.generator import Generator
    from app.pipeline import build_quiz
    generator = Generator()
    if generator.mode != "model":
        raise SystemExit("Cần đặt MODEL_DIR: không đánh giá câu hỏi demo.")
    items = []
    for f in files:
        items += build_quiz(extract_text(f, Path(f).read_bytes()), generator, 50)
    with open("human_eval.csv", "w", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(["id", "question", "A", "B", "C", "D", "answer", "evidence",
                    *CRITERIA, "comment"])
        for i, q in enumerate(items[:50], 1):
            w.writerow([i, q["question"], *q["options"], "ABCD"[q["correct"]], q["evidence"]])
    print(f"Đã tạo {len(items[:50])}/50 mẫu")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2:])
    else:
        read = lambda f: list(csv.DictReader(open(f, encoding="utf-8-sig")))
        report = json.dumps(summarize(read(sys.argv[2]), read(sys.argv[3])), indent=2)
        Path("human_eval_summary.json").write_text(report, encoding="utf-8")
        print(report)
