"""Flatten and prepare HVU_QA question generation data."""
import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from quizgen.data import build_input, build_token_limited_input  # noqa: E402


def normalize(value):
    return " ".join(unicodedata.normalize("NFC", value or "").split()) if isinstance(value, str) else ""


def flatten_records(records):
    samples, dropped, starts, total_qas = [], Counter(), Counter(), 0
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            dropped["record_not_object"] += 1
            continue
        data = record.get("data")
        if not isinstance(data, dict) or not isinstance(data.get("paragraphs"), list):
            dropped["data_or_paragraphs_invalid"] += 1
            continue
        for paragraph in data["paragraphs"]:
            if not isinstance(paragraph, dict):
                dropped["paragraph_not_object"] += 1
                continue
            raw_context = paragraph.get("context")
            if not isinstance(raw_context, str):
                dropped["context_not_string"] += 1
                continue
            context = normalize(raw_context)
            if not isinstance(paragraph.get("qas"), list):
                dropped["qas_not_list"] += 1
                continue
            for qa in paragraph["qas"]:
                total_qas += 1
                if not isinstance(qa, dict):
                    dropped["qa_not_object"] += 1
                    continue
                if not isinstance(qa.get("question"), str):
                    dropped["question_not_string"] += 1
                    continue
                if not isinstance(qa.get("answers"), list):
                    dropped["answers_not_list"] += 1
                    continue
                answers = qa["answers"]
                malformed = False
                for entry in answers:
                    if not isinstance(entry, dict):
                        dropped["answer_not_object"] += 1
                        malformed = True
                        continue
                    if not isinstance(entry.get("text"), str):
                        dropped["answer_text_not_string"] += 1
                        malformed = True
                    offset = entry.get("answer_start")
                    if offset is not None and (not isinstance(offset, int) or isinstance(offset, bool)):
                        dropped["answer_start_invalid_type"] += 1
                        malformed = True
                if malformed:
                    continue
                impossible = qa.get("is_impossible", False)
                if not isinstance(impossible, bool):
                    dropped["is_impossible_not_boolean"] += 1
                    continue
                if impossible:
                    dropped["impossible"] += 1
                    continue
                # Multiple spans are alternatives; validate all, then use the first non-empty span.
                selected_answer = next((entry for entry in answers if normalize(entry["text"])), None)
                raw_answer = selected_answer["text"] if selected_answer else ""
                answer_start = selected_answer.get("answer_start") if selected_answer else None
                question = normalize(qa.get("question"))
                answer = normalize(raw_answer)
                if not context:
                    dropped["empty_context"] += 1
                    continue
                if not question:
                    dropped["empty_question"] += 1
                    continue
                if not answer:
                    dropped["empty_answer"] += 1
                    continue
                # Validate the source offset before normalization changes codepoint positions.
                raw_match = (isinstance(answer_start, int) and not isinstance(answer_start, bool) and
                             0 <= answer_start <= len(raw_context) - len(raw_answer) and
                             raw_context[answer_start:answer_start + len(raw_answer)] == raw_answer)
                occurrences = find_occurrences(raw_context, raw_answer)
                if answer_start is None:
                    starts["missing"] += 1
                    if not occurrences:
                        dropped["answer_not_in_context"] += 1
                        continue
                elif raw_match:
                    starts["correct"] += 1
                else:
                    if len(occurrences) == 1:
                        starts["recovered"] += 1
                    elif len(occurrences) > 1:
                        starts["ambiguous"] += 1
                    else:
                        starts["not_found"] += 1
                    if not occurrences:
                        dropped["answer_not_in_context"] += 1
                        continue
                key = (context, answer, question)
                if key in seen:
                    dropped["duplicate_qa"] += 1
                    continue
                seen.add(key)
                samples.append({"context": context, "answer": answer, "question": question,
                                "input_text": build_input(context, answer), "target_text": question,
                                "id": str(qa.get("id", ""))})
    statuses = ("correct", "recovered", "ambiguous", "missing", "not_found")
    start_counts = {status: starts[status] for status in statuses}
    start_total = sum(start_counts.values())
    if start_total != sum(starts.values()):
        raise ValueError("answer_start status accounting mismatch")
    return samples, {"total_qas": total_qas, "valid_qas": len(samples),
                     "dropped": dict(dropped), "answer_start": start_counts,
                     "answer_start_status_total": start_total}


def find_occurrences(text, needle):
    """Return all overlapping exact occurrences of needle in text."""
    if not needle:
        return []
    found, start = [], 0
    while True:
        index = text.find(needle, start)
        if index < 0:
            return found
        found.append(index)
        start = index + 1


def split_by_context(samples, seed=42, ratios=(.8, .1, .1)):
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["context"]].append(sample)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    targets = [len(samples) * ratio for ratio in ratios]
    result = {"train": [], "validation": [], "test": []}
    names = list(result)
    counts = [0, 0, 0]
    # Greedy deterministic assignment by remaining sample counts.
    for context in keys:
        index = min(range(3), key=lambda i: (counts[i] / max(targets[i], 1), i))
        result[names[index]].extend(groups[context])
        counts[index] += len(groups[context])
    return result, {name: len({s["context"] for s in rows}) for name, rows in result.items()}


def token_stats(texts, tokenizer, maximum):
    lengths = sorted(len(tokenizer(text, truncation=False).input_ids)
                     for text in texts if isinstance(text, str) and text.strip())
    n = len(lengths)
    over = sum(length > maximum for length in lengths)
    return {"samples": n, "minimum": lengths[0] if n else 0,
            "median": (lengths[(n - 1) // 2] + lengths[n // 2]) / 2 if n else 0,
            "mean": sum(lengths) / n if n else 0,
            "p95": lengths[max(0, math.ceil(.95 * n) - 1)] if n else 0,
            "maximum": lengths[-1] if n else 0, "over_limit": over,
            "over_limit_percent": 100 * over / n if n else 0, "configured_maximum": maximum}


def prepare_samples(samples, tokenizer, source_length=512, target_length=64):
    kept, dropped = [], Counter()
    for sample in samples:
        try:
            source = build_token_limited_input(sample["context"], sample["answer"], tokenizer, source_length)
        except ValueError:
            dropped["answer_exceeds_source_length"] += 1
            continue
        target = sample["question"]
        if len(tokenizer(target, truncation=False).input_ids) > target_length:
            dropped["question_exceeds_target_length"] += 1
            continue
        kept.append({"id": sample["id"], "context": sample["context"], "answer": sample["answer"],
                     "input_text": source, "target_text": target})
    return kept, dict(dropped)


def write_preprocessing(records, tokenizer, output, source_length=512, target_length=64,
                        seed=42, revision=None, raw_sha256=None):
    samples, audit = flatten_records(records)
    prefilter_source = token_stats([build_input(s["context"], s["answer"]) for s in samples], tokenizer, source_length)
    prefilter_target = token_stats([s["question"] for s in samples], tokenizer, target_length)
    samples, length_dropped = prepare_samples(samples, tokenizer, source_length, target_length)
    splits, group_counts = split_by_context(samples, seed)
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    backup = None
    try:
        contexts, stats, file_hashes = {}, {}, {}
        for name, rows in splits.items():
            path = staging / f"{name}.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            file_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            contexts[name] = {row["context"] for row in rows}
            stats[name] = {"samples": len(rows), "context_groups": group_counts[name],
                           "source_tokens": token_stats([r["input_text"] for r in rows], tokenizer, source_length),
                           "target_tokens": token_stats([r["target_text"] for r in rows], tokenizer, target_length)}
        kept = sum(len(rows) for rows in splits.values())
        manifest = {"dataset": "DANGDOCAO/GeneratingQuestions", "revision": revision,
                "seed": seed, "target_ratios": {"train": .8, "validation": .1, "test": .1},
                "total_records": len(records), "total_qas": audit["total_qas"],
                "valid_qas": audit["valid_qas"], "retained_samples": kept,
                "actual_split_ratios": {name: len(rows) / kept if kept else 0 for name, rows in splits.items()},
                "dropped": {**audit["dropped"], **length_dropped},
                "answer_start": audit["answer_start"], "unique_contexts": len({s["context"] for s in samples}),
                "answer_start_semantics": (
                    "Mutually exclusive status per eligible QA: correct offset; recovered wrong offset with one match; "
                    "ambiguous wrong offset with multiple overlapping matches; missing offset; not_found wrong offset with no match. "
                    "A missing offset with no answer match is status missing and is also counted in dropped.answer_not_in_context."),
                "answer_start_status_total": audit["answer_start_status_total"],
                "answer_selection_policy": "Validate every answer entry, then select the first non-empty answer text because entries are alternative reference spans; do not combine them.",
                "is_impossible_policy": "Missing is_impossible defaults to false; only boolean false is answerable and boolean true is excluded. Other types are malformed.",
                "pre_filter_source_tokens": prefilter_source, "pre_filter_target_tokens": prefilter_target,
                "file_sha256": file_hashes,
                "splits": stats, "context_leakage": any(contexts[a] & contexts[b]
                    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))),
                    "raw_sha256": raw_sha256}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        validate_staged_output(staging, manifest)
        if output.exists():
            if any(output.iterdir()):
                raise SystemExit(f"Refusing to overwrite non-empty output directory: {output}")
            backup = Path(tempfile.mkdtemp(prefix=f".{output.name}.backup-", dir=output.parent))
            backup.rmdir()
            output.rename(backup)
        try:
            staging.rename(output)
        except Exception:
            if backup is not None and backup.exists() and not output.exists():
                backup.rename(output)
            raise
        if backup is not None:
            backup.rmdir()
        return manifest
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        if backup is not None and backup.exists() and not output.exists():
            backup.rename(output)
        raise


def validate_staged_output(staging, manifest):
    if manifest["answer_start_status_total"] != sum(manifest["answer_start"].values()):
        raise ValueError("answer_start manifest status counts do not add up")
    expected = {"train", "validation", "test"}
    if set(manifest["splits"]) != expected or set(manifest["file_sha256"]) != expected:
        raise ValueError("manifest split entries are incomplete")
    total = 0
    for name in sorted(expected):
        path = Path(staging) / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != manifest["splits"][name]["samples"]:
            raise ValueError(f"sample count mismatch for {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["file_sha256"][name]:
            raise ValueError(f"checksum mismatch for {name}")
        if any(not all(isinstance(row.get(key), str) for key in ("context", "answer", "input_text", "target_text"))
               for row in rows):
            raise ValueError(f"invalid output row in {name}")
        total += len(rows)
    stored = json.loads((Path(staging) / "manifest.json").read_text(encoding="utf-8"))
    if stored != manifest or total != manifest["retained_samples"]:
        raise ValueError("manifest validation failed")
    if manifest["context_leakage"]:
        raise ValueError("context leakage detected before publish")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=str(ROOT / "data" / "hvu_qa" / "raw" / "train.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "data" / "hvu_qa" / "processed"))
    parser.add_argument("--tokenizer", default="VietAI/vit5-base")
    parser.add_argument("--source-length", type=int, default=512)
    parser.add_argument("--target-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    records = [json.loads(line) for line in Path(args.raw).read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest = write_preprocessing(records, tokenizer, args.output, args.source_length, args.target_length, args.seed, raw_sha256=hashlib.sha256(Path(args.raw).read_bytes()).hexdigest())
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

