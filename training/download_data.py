"""Download the nested HVU_QA source into an isolated, immutable raw directory."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = "DANGDOCAO/GeneratingQuestions"
OUT = Path(__file__).resolve().parents[1] / "data" / "hvu_qa" / "raw"
REQUIRED_SPLITS = {"train"}


def validate_splits(dataset):
    missing = REQUIRED_SPLITS.difference(dataset.keys())
    if missing:
        raise SystemExit(f"Dataset missing required split(s): {sorted(missing)}")


def validate_schema(row):
    if not isinstance(row, dict):
        raise ValueError("record_not_object")
    if not isinstance(row.get("data"), dict):
        raise ValueError("data_not_object")
    if not isinstance(row["data"].get("paragraphs"), list):
        raise ValueError("paragraphs_not_list")


def schema_counts(records):
    from collections import Counter
    counts = Counter()
    for record in records:
        try:
            validate_schema(record)
        except ValueError as error:
            counts[str(error)] += 1
            continue
        for paragraph in record["data"]["paragraphs"]:
            if not isinstance(paragraph, dict):
                counts["paragraph_not_object"] += 1
                continue
            if not isinstance(paragraph.get("context"), str):
                counts["context_not_string"] += 1
            if not isinstance(paragraph.get("qas"), list):
                counts["qas_not_list"] += 1
                continue
            for qa in paragraph["qas"]:
                if not isinstance(qa, dict):
                    counts["qa_not_object"] += 1
                    continue
                if not isinstance(qa.get("question"), str):
                    counts["question_not_string"] += 1
                answers = qa.get("answers")
                if not isinstance(answers, list):
                    counts["answers_not_list"] += 1
                    continue
                for answer in answers:
                    if not isinstance(answer, dict):
                        counts["answer_not_object"] += 1
                    else:
                        if not isinstance(answer.get("text"), str):
                            counts["answer_text_not_string"] += 1
                        offset = answer.get("answer_start")
                        if offset is not None and (not isinstance(offset, int) or isinstance(offset, bool)):
                            counts["answer_start_invalid_type"] += 1
    return dict(counts)


def validate_existing(out, repo, requested_revision):
    if not out.exists():
        return False
    manifest_path = out / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit("Existing raw directory has no manifest; refusing overwrite")
    try:
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or not isinstance(meta.get("splits"), dict):
            raise ValueError("manifest structure invalid")
        if meta.get("repo") != repo:
            raise ValueError("repository mismatch")
        if meta.get("revision") != requested_revision:
            raise ValueError("revision mismatch")
        if not REQUIRED_SPLITS.issubset(meta["splits"]):
            raise ValueError("manifest is missing a required split")
        for name, details in meta["splits"].items():
            if not isinstance(name, str) or Path(name).name != name or not isinstance(details, dict):
                raise ValueError(f"invalid raw split entry {name!r}")
            path = out / f"{name}.jsonl"
            if not path.is_file() or not isinstance(details.get("sha256"), str):
                raise ValueError(f"missing or invalid raw split {name}")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != details.get("sha256"):
                raise ValueError(f"checksum mismatch for {name}")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"Existing raw manifest/data invalid: {error}") from error
    return True


def main():
    import os
    import shutil
    import tempfile
    from datasets import load_dataset
    from huggingface_hub import HfApi

    try:
        revision = HfApi().dataset_info(REPO).sha
        if validate_existing(OUT, REPO, revision):
            print((OUT / "manifest.json").read_text(encoding="utf-8"))
            return
        dataset = load_dataset(REPO, revision=revision)
        validate_splits(dataset)
        for row in dataset["train"]:
            validate_schema(row)
    except Exception as error:
        raise SystemExit(f"Download/schema validation failed: {error}") from error
    OUT.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="hvu-qa-", dir=OUT.parent))
    try:
        meta = {"repo": REPO, "revision": revision,
                "downloaded_at": datetime.now(timezone.utc).isoformat(), "splits": {},
                "schema_invalid": schema_counts(dataset["train"])}
        path = staging / "train.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for row in dataset["train"]:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        meta["splits"]["train"] = {"rows": len(dataset["train"]),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        (staging / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(staging, OUT)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
