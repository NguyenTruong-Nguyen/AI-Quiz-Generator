"""BLEU, ROUGE, METEOR, BERTScore và 50 mẫu cho human evaluation."""
import argparse
import csv
import json
from pathlib import Path

from metrics import NAMES, compute


def resolve_split(data_path, explicit_split=None):
    """Infer common split filenames or require an explicit split for aliases."""
    if explicit_split:
        return explicit_split
    stem = Path(data_path).stem.lower()
    if stem in {"test", "test_data", "test_set"}:
        return "test"
    if stem in {"validation", "valid", "val", "validation_data"}:
        return "validation"
    if stem in {"train", "train_data"}:
        return "train"
    raise SystemExit("Không xác định được split từ tên file; hãy truyền --split.")


def validate_test_access(split, final_test):
    if split == "test" and not final_test:
        raise SystemExit("Test set chỉ dùng cho đánh giá cuối: thêm --final-test.")


def main():
    import evaluate
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="data/processed/validation.jsonl")
    p.add_argument("--out", default="results/finetuned")
    p.add_argument("--split", choices=["train", "validation", "test"])
    p.add_argument("--final-test", action="store_true")
    p.add_argument("--metrics", nargs="+", choices=NAMES, default=list(NAMES))
    a = p.parse_args()
    split = resolve_split(a.data, a.split)
    validate_test_access(split, a.final_test)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    refs = {}
    with open(a.data, encoding="utf-8") as f:
        for row in map(json.loads, f):
            refs.setdefault(row["input_text"], []).append(row["target_text"])
    inputs = list(refs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model).to(device).eval()
    preds = []
    for i in range(0, len(inputs), 16):
        batch = tok(inputs[i:i + 16], return_tensors="pt", padding=True,
                    truncation=True, max_length=512,
                    return_token_type_ids=False).to(device)
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=64, num_beams=4)
        preds += tok.batch_decode(out, skip_special_tokens=True)

    golds = [refs[x] for x in inputs]

    def overlap(pred, gold):  # để xếp các câu yếu nhất lên đầu khi phân tích lỗi
        x = set(pred.lower().split())
        return max(len(x & set(g.lower().split())) / max(len(x | set(g.lower().split())), 1)
                   for g in gold)

    rows = sorted(zip(inputs, preds, golds), key=lambda row: overlap(row[1], row[2]))
    with open(out_dir / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input", "prediction", "references", "overlap"])
        for x, pred, gold in rows:
            w.writerow([x, pred, " | ".join(gold), round(overlap(pred, gold), 3)])

    # predictions đã lưu ở trên; metric lỗi không làm mất chúng
    scores, errors = compute(a.metrics, preds, golds, evaluate.load)
    scores.update(model=a.model, data=a.data, samples=len(inputs))
    print(json.dumps(scores, indent=2))
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
        raise SystemExit("Metric lỗi: " + json.dumps(errors, ensure_ascii=False))
    full = set(a.metrics) == set(NAMES)
    name = "metrics.json" if full else f"metrics_{'_'.join(a.metrics)}.json"
    (out_dir / name).write_text(json.dumps(scores, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
