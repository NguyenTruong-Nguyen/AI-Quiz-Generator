import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "training"))
import train  # noqa: E402
import download_data  # noqa: E402
import evaluate_model  # noqa: E402
import hashlib
import json
from download_data import validate_existing, schema_counts  # noqa: E402
sys.path.insert(0, str(root / "backend"))
sys.path.insert(0, str(root / "training"))
from quizgen.data import build_token_limited_input  # noqa: E402
from prepare_data import token_stats  # noqa: E402


class TinyTokenizer:
    def __call__(self, text, truncation=False):
        return SimpleNamespace(input_ids=text.split())


@pytest.mark.parametrize("texts,maximum,expected_over,expected_pct,expected_p95", [
    (["a", "a b", "a b c", "a b c d"], 2, 2, 50.0, 4),
])
def test_token_stats_percentile_and_over_limit(texts, maximum, expected_over,
                                               expected_pct, expected_p95):
    stats = token_stats(texts, TinyTokenizer(), maximum)
    assert stats["samples"] == 4
    assert stats["minimum"] == 1 and stats["maximum"] == 4
    assert stats["median"] == 2.5 and stats["mean"] == 2.5
    assert stats["p95"] == expected_p95
    assert stats["over_limit"] == expected_over
    assert stats["over_limit_percent"] == expected_pct


def test_token_stats_empty_and_invalid_samples():
    stats = token_stats([None, "", "  "], TinyTokenizer(), 64)
    assert stats["samples"] == 0 and stats["over_limit_percent"] == 0


def test_source_and_target_stats_and_exceeding_limits():
    tok = TinyTokenizer()
    inputs = token_stats(["one two", "one two three"], tok, 2)
    targets = token_stats(["x", "x y z"], tok, 2)
    assert inputs["over_limit"] == targets["over_limit"] == 1
    assert inputs["over_limit_percent"] == targets["over_limit_percent"] == 50


@pytest.mark.parametrize("key,value", [
    ("source_length", 256), ("target_length", 32), ("batch", 2),
    ("gradient_accumulation", 8), ("gradient_checkpointing", False),
])
def test_resume_rejects_changed_training_settings(tmp_path, key, value):
    args = config_args()
    path = tmp_path / "train_config.json"
    path.write_text(__import__("json").dumps(config_data(args)), encoding="utf-8")
    changed = vars(args).copy()
    changed[key] = value
    with pytest.raises(SystemExit, match="--output"):
        train.validate_resume_checkpoint("checkpoint-1", path, SimpleNamespace(**changed))


def config_args(**overrides):
    values = {"model": "model-a", "batch": 4, "lr": 5e-5, "seed": 42,
              "epochs": 3, "limit": 0, "steps": 200, "precision": "fp32",
              "gradient_accumulation": 4, "gradient_checkpointing": True,
              "source_length": 512, "target_length": 64}
    values.update(overrides)
    return SimpleNamespace(**values)


def config_data(args, hashes=None):
    return {**vars(args), "data_sha256": hashes or {"train": "a", "validation": "b"}}


def test_resume_with_matching_config_is_allowed(tmp_path):
    args = config_args()
    path = tmp_path / "train_config.json"
    path.write_text(__import__("json").dumps(config_data(args)), encoding="utf-8")
    old = train.validate_resume_checkpoint("checkpoint-1", path, args)
    train.validate_resume_data("checkpoint-1", old, {"train": "a", "validation": "b"})


def test_resume_without_config_is_rejected(tmp_path):
    with pytest.raises(SystemExit, match="train_config.json"):
        train.validate_resume_checkpoint("checkpoint-1", tmp_path / "train_config.json",
                                         config_args())


def test_resume_with_malformed_config_is_rejected(tmp_path):
    path = tmp_path / "train_config.json"
    path.write_text("{bad json", encoding="utf-8")
    with pytest.raises(SystemExit, match="train_config.json"):
        train.validate_resume_checkpoint("checkpoint-1", path, config_args())


def test_resume_with_changed_args_is_rejected(tmp_path):
    path = tmp_path / "train_config.json"
    path.write_text(__import__("json").dumps(config_data(config_args())), encoding="utf-8")
    with pytest.raises(SystemExit, match="--output"):
        train.validate_resume_checkpoint("checkpoint-1", path, config_args(batch=2))


def test_new_training_without_checkpoint_is_allowed(tmp_path):
    assert train.validate_resume_checkpoint(None, tmp_path / "missing.json", config_args()) is None
    train.validate_resume_data(None, None, {"train": "a", "validation": "b"})


def test_resume_changed_data_is_rejected(tmp_path):
    args = config_args()
    path = tmp_path / "train_config.json"
    path.write_text(__import__("json").dumps(config_data(args)), encoding="utf-8")
    old = train.validate_resume_checkpoint("checkpoint-1", path, args)
    with pytest.raises(SystemExit, match="--output"):
        train.validate_resume_data("checkpoint-1", old, {"train": "changed", "validation": "b"})


@pytest.mark.parametrize("dataset", [
    {"train": []},
    {},
    {"validation": [], "test": []},
])
def test_download_data_requires_all_splits(dataset):
    if set(dataset) == download_data.REQUIRED_SPLITS:
        download_data.validate_splits(dataset)
    else:
        with pytest.raises(SystemExit, match="missing required split"):
            download_data.validate_splits(dataset)


def test_raw_download_existing_revision_and_checksum_validation(tmp_path):
    out = tmp_path / "raw"
    out.mkdir()
    data = out / "train.jsonl"
    data.write_text('{"x":1}\n', encoding="utf-8")
    meta = {"repo": download_data.REPO, "revision": "abc", "splits": {
        "train": {"sha256": hashlib.sha256(data.read_bytes()).hexdigest()}}}
    (out / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    assert validate_existing(out, download_data.REPO, "abc") is True
    with pytest.raises(SystemExit, match="revision mismatch"):
        validate_existing(out, download_data.REPO, "def")
    data.write_text("changed", encoding="utf-8")
    with pytest.raises(SystemExit, match="checksum mismatch"):
        validate_existing(out, download_data.REPO, "abc")
    assert data.read_text(encoding="utf-8") == "changed"


@pytest.mark.parametrize("make_manifest,expected", [
    (False, "no manifest"), (True, "manifest structure invalid"),
])
def test_raw_download_rejects_missing_or_invalid_manifest(tmp_path, make_manifest, expected):
    out = tmp_path / "raw"
    out.mkdir()
    if make_manifest:
        (out / "manifest.json").write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit, match=expected):
        validate_existing(out, download_data.REPO, "rev")


def test_raw_download_accepts_missing_directory():
    from pathlib import Path
    assert validate_existing(Path("path-that-does-not-exist"), download_data.REPO, "rev") is False


def test_deep_schema_counts_bad_items_but_keeps_counting_valid_neighbor():
    records = [{"data": {"paragraphs": [None, {"context": "ok", "qas": [
        None, {"question": "q", "answers": [{"text": "a", "answer_start": True}]},
        {"question": "ok", "answers": [{"text": "a", "answer_start": 0}]}
    ]}]}}]
    counts = schema_counts(records)
    assert counts["paragraph_not_object"] == 1
    assert counts["qa_not_object"] == 1
    assert counts["answer_start_invalid_type"] == 1


@pytest.mark.parametrize("record,reason", [
    (None, "record_not_object"),
    ({"data": []}, "data_not_object"),
    ({"data": {"paragraphs": {}}}, "paragraphs_not_list"),
    ({"data": {"paragraphs": [{"context": 3, "qas": []}]}}, "context_not_string"),
    ({"data": {"paragraphs": [{"context": "x", "qas": "bad"}]}}, "qas_not_list"),
    ({"data": {"paragraphs": [{"context": "x", "qas": [{"question": None, "answers": 1}]}]}},
     "question_not_string"),
])
def test_deep_schema_reports_each_invalid_type(record, reason):
    assert schema_counts([record])[reason] == 1


def test_validation_evaluation_does_not_require_final_test():
    evaluate_model.validate_test_access("validation", False)


def test_test_evaluation_requires_final_test_flag():
    with pytest.raises(SystemExit, match="--final-test"):
        evaluate_model.validate_test_access("test", False)


def test_test_evaluation_allowed_with_final_test_flag():
    evaluate_model.validate_test_access("test", True)


def test_test_alias_is_detected_and_protected():
    assert evaluate_model.resolve_split("exports/heldout_data.jsonl", "test") == "test"
    with pytest.raises(SystemExit, match="--final-test"):
        evaluate_model.validate_test_access(
            evaluate_model.resolve_split("exports/heldout_data.jsonl", "test"), False)


def test_unknown_evaluation_path_requires_explicit_split():
    with pytest.raises(SystemExit, match="--split"):
        evaluate_model.resolve_split("exports/heldout_data.jsonl")


