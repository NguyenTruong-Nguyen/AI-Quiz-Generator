"""Chuyển dữ liệu QA (UIT-ViQuAD 2.0) thành dữ liệu Question Generation."""
import json
import unicodedata
from collections import Counter
from pathlib import Path


def normalize(text):
    """Chuẩn hóa Unicode NFC và gộp khoảng trắng."""
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def build_input(context, answer, answer_first=False):
    parts = [f"context: {context}" if context else "context:", f"answer: {answer}"]
    if answer_first:
        parts.reverse()
    return " ".join(parts)


def build_token_limited_input(context, answer, tokenizer, max_length=512, answer_first=False):
    """Build an input within max_length tokens while retaining the complete answer.

    Context is shortened from its end. Raises ValueError if the answer and the
    input markers cannot fit; callers must not silently drop answer tokens.
    """
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    context, answer = normalize(context), normalize(answer)
    def count(text):
        return len(tokenizer(text, add_special_tokens=True, truncation=False).input_ids)
    if count(build_input("", answer, answer_first)) > max_length:
        raise ValueError("answer exceeds the available input token budget")
    # Tokenize context separately, then retain the largest prefix that fits.
    context_ids = tokenizer(context, add_special_tokens=False, truncation=False).input_ids
    lo, hi, best = 0, len(context_ids), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        clipped = tokenizer.decode(context_ids[:mid], skip_special_tokens=True)
        candidate = build_input(clipped, answer, answer_first)
        if count(candidate) <= max_length:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    clipped = tokenizer.decode(context_ids[:best], skip_special_tokens=True)
    return build_input(clipped, answer, answer_first)


def convert(row, answer_first=False):
    """Trả về (mẫu, None) hoặc (None, lý do loại). Không sửa row gốc."""
    if row.get("is_impossible"):
        return None, "khong_tra_loi_duoc"
    texts = (row.get("answers") or {}).get("text") or []
    answer = normalize(texts[0]) if texts else ""
    context = normalize(row.get("context"))
    question = normalize(row.get("question"))
    if not answer:
        return None, "thieu_dap_an"
    if not context or not question:
        return None, "thieu_context_hoac_cau_hoi"
    if answer not in context:
        return None, "dap_an_khong_nam_trong_context"
    return {
        "id": row["id"],
        "context": context,
        "answer": answer,
        "input_text": build_input(context, answer, answer_first),
        "target_text": question,
    }, None


def prepare_split(rows, answer_first=False):
    samples, dropped, seen = [], Counter(), set()
    for row in rows:
        sample, reason = convert(row, answer_first)
        if sample is None:
            dropped[reason] += 1
            continue
        key = (sample["input_text"], sample["target_text"])
        if key in seen:
            dropped["trung_lap"] += 1
            continue
        seen.add(key)
        samples.append(sample)
    return samples, dict(dropped)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
