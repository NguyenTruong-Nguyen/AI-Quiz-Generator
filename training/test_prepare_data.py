import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import prepare_data
from prepare_data import flatten_records, split_by_context, token_stats, prepare_samples, write_preprocessing


class Tok:
    def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
        return SimpleNamespace(input_ids=text.split())
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


def qa(question="q", answer="a", start=0, impossible=False):
    return {"id": question, "question": question, "is_impossible": impossible,
            "answers": [{"text": answer, "answer_start": start}]}


def test_flatten_nested_paragraphs_and_multiple_qas():
    rows = [{"data": {"paragraphs": [
        {"context": "a in first", "qas": [qa("q1", "a"), qa("q2", "a")]},
        {"context": "b in second", "qas": [qa("q3", "b")]},
    ]}}]
    samples, report = flatten_records(rows)
    assert len(samples) == 3 and report["total_qas"] == 3


def test_cleaning_impossible_empty_and_missing_answers():
    rows = [{"data": {"paragraphs": [{"context": "a", "qas": [
        qa("impossible", impossible=True), qa("", "a"), qa("no answer", ""), qa("missing", "z")]}]}}]
    samples, report = flatten_records(rows)
    assert samples == []
    assert report["dropped"]["impossible"] == 1
    assert report["dropped"]["empty_question"] == 1
    assert report["dropped"]["empty_answer"] == 1
    assert report["dropped"]["answer_not_in_context"] == 1


def test_empty_context_is_dropped():
    rows = [{"data": {"paragraphs": [{"context": "", "qas": [qa("q")]}]}}]
    samples, report = flatten_records(rows)
    assert not samples and report["dropped"]["empty_context"] == 1


def test_wrong_answer_start_recovered_and_ambiguous_recorded():
    rows = [{"data": {"paragraphs": [{"context": "a then a", "qas": [qa("q", "a", 999)]}]}}]
    samples, report = flatten_records(rows)
    assert len(samples) == 1
    assert report["answer_start"]["ambiguous"] == 1


def test_overlapping_answer_matches_are_ambiguous_not_unique():
    rows = [{"data": {"paragraphs": [{"context": "aaa", "qas": [qa("q", "aa", 2)]}]}}]
    samples, report = flatten_records(rows)
    assert len(samples) == 1
    assert report["answer_start"]["ambiguous"] == 1
    assert report["answer_start"]["ambiguous"] == 1


def test_unicode_and_outer_whitespace_use_raw_offset():
    context = "  Cafe\u0301 answer  "
    answer = "answer"
    item = qa("q", answer, context.index(answer))
    rows = [{"data": {"paragraphs": [{"context": context, "qas": [item]}]}}]
    samples, report = flatten_records(rows)
    assert len(samples) == 1
    assert report["answer_start"]["correct"] == 1


def test_wrong_unique_offset_is_recovered_and_missing_offset_recorded():
    item = qa("q", "answer", 0)
    missing = qa("q2", "answer")
    missing["answers"][0].pop("answer_start")
    rows = [{"data": {"paragraphs": [{"context": "prefix answer", "qas": [item, missing]}]}}]
    samples, report = flatten_records(rows)
    assert len(samples) == 2
    assert report["answer_start"]["recovered"] == 1
    assert report["answer_start"]["missing"] == 1


def test_negative_offset_with_one_occurrence_is_recovered_not_correct():
    samples, report = flatten_records([{"data": {"paragraphs": [
        {"context": "answerxx", "qas": [qa("q", "answer", -8)]}]}}])
    assert len(samples) == 1
    assert report["answer_start"]["recovered"] == 1
    assert report["answer_start"]["correct"] == 0


def test_negative_offset_with_overlapping_occurrences_is_ambiguous():
    samples, report = flatten_records([{"data": {"paragraphs": [
        {"context": "aaa", "qas": [qa("q", "aa", -3)]}]}}])
    assert len(samples) == 1
    assert report["answer_start"]["ambiguous"] == 1
    assert report["answer_start"]["correct"] == 0


def test_negative_offset_with_no_occurrence_is_not_found_and_filtered():
    samples, report = flatten_records([{"data": {"paragraphs": [
        {"context": "answerxx", "qas": [qa("q", "missing", -1)]}]}}])
    assert samples == []
    assert report["answer_start"]["not_found"] == 1
    assert report["answer_start"]["correct"] == 0
    assert report["dropped"]["answer_not_in_context"] == 1


def test_offset_zero_remains_correct():
    samples, report = flatten_records([{"data": {"paragraphs": [
        {"context": "answerxx", "qas": [qa("q", "answer", 0)]}]}}])
    assert len(samples) == 1
    assert report["answer_start"]["correct"] == 1


def test_bad_qa_schema_does_not_discard_valid_neighbor():
    row = {"data": {"paragraphs": [{"context": "a", "qas": [None, qa("q")]}]}}
    samples, audit = flatten_records([row])
    assert len(samples) == 1 and audit["dropped"]["qa_not_object"] == 1


@pytest.mark.parametrize("flag,kept,reason", [
    (True, False, "impossible"), (False, True, None), (None, True, None),
    ("false", False, "is_impossible_not_boolean"), (1, False, "is_impossible_not_boolean"),
])
def test_is_impossible_requires_boolean_and_missing_defaults_false(flag, kept, reason):
    item = qa("q")
    if flag is None:
        item.pop("is_impossible")
    else:
        item["is_impossible"] = flag
    samples, report = flatten_records([{"data": {"paragraphs": [{"context": "a", "qas": [item]}]}}])
    assert bool(samples) is kept
    if reason:
        assert report["dropped"][reason] == 1


def test_all_answer_entries_are_validated_before_first_is_selected():
    item = qa("q", "first", 0)
    item["answers"].append({"text": "second", "answer_start": True})
    samples, report = flatten_records([{"data": {"paragraphs": [{"context": "first second", "qas": [item]}]}}])
    assert samples == []
    assert report["dropped"]["answer_start_invalid_type"] == 1


def test_first_valid_answer_is_selected_without_combining_entries():
    item = qa("q", "", 0)
    item["answers"].append({"text": "second", "answer_start": 6})
    samples, _ = flatten_records([{"data": {"paragraphs": [{"context": "first second", "qas": [item]}]}}])
    assert len(samples) == 1 and samples[0]["answer"] == "second"


def test_selected_answer_does_not_combine_multiple_spans():
    item = qa("q", "first", 0)
    item["answers"].append({"text": "second", "answer_start": 6})
    samples, _ = flatten_records([{"data": {"paragraphs": [{"context": "first second", "qas": [item]}]}}])
    assert len(samples) == 1 and samples[0]["answer"] == "first"


def test_missing_answer_start_is_recorded():
    item = qa("q", "a")
    item["answers"][0].pop("answer_start")
    _, report = flatten_records([{"data": {"paragraphs": [{"context": "a", "qas": [item]}]}}])
    assert report["answer_start"]["missing"] == 1


def test_offset_statuses_are_mutually_exclusive_and_consistent():
    missing = qa("missing", "a")
    missing["answers"][0].pop("answer_start")
    records = [{"data": {"paragraphs": [
        {"context": "aaa", "qas": [qa("correct", "aa", 0), qa("ambiguous", "aa", 2)]},
        {"context": "x answer", "qas": [qa("recovered", "answer", 0), missing]},
        {"context": "nothing", "qas": [qa("notfound", "absent", 0)]},
    ]}}]
    samples, audit = flatten_records(records)
    counts = audit["answer_start"]
    assert counts == {"correct": 1, "recovered": 1, "ambiguous": 1, "missing": 1, "not_found": 1}
    assert audit["answer_start_status_total"] == sum(counts.values()) == 5
    assert len(samples) == 4


def test_duplicate_qa_is_removed():
    row = {"data": {"paragraphs": [{"context": "a", "qas": [qa("q"), qa("q")]}]}}
    samples, report = flatten_records([row])
    assert len(samples) == 1 and report["dropped"]["duplicate_qa"] == 1


def test_group_split_is_reproducible_and_has_no_context_leakage():
    samples = [{"context": f"c{i}", "id": str(j)} for i in range(12) for j in range(2)]
    one, _ = split_by_context(samples, seed=42)
    two, _ = split_by_context(samples, seed=42)
    assert one == two
    contexts = [{row["context"] for row in one[name]} for name in ("train", "validation", "test")]
    assert not contexts[0] & contexts[1] and not contexts[0] & contexts[2] and not contexts[1] & contexts[2]


def test_stats_and_length_exclusions():
    tok = Tok()
    stats = token_stats(["a", "a b", "a b c", "a b c d"], tok, 2)
    assert (stats["minimum"], stats["median"], stats["mean"], stats["p95"], stats["maximum"]) == (1, 2.5, 2.5, 4, 4)
    assert stats["over_limit"] == 2 and stats["over_limit_percent"] == 50
    samples = [{"id": "1", "context": "a b c d", "answer": "a b c d", "question": "q"},
               {"id": "2", "context": "a", "answer": "a", "question": "q x y"}]
    kept, dropped = prepare_samples(samples, tok, source_length=5, target_length=2)
    assert kept == []
    assert dropped == {"answer_exceeds_source_length": 1, "question_exceeds_target_length": 1}


def test_manifest_counts_are_derived_from_fixture():
    rows = [{"data": {"paragraphs": [{"context": "a", "qas": [qa("q")] }]}}]
    samples, audit = flatten_records(rows)
    assert audit["total_qas"] == len(samples) == 1


def test_full_preprocessing_manifest_matches_written_splits(tmp_path):
    records = [
        {"data": {"paragraphs": [{"context": "ctx one answer", "qas": [qa("q1", "answer", 8), qa("q1", "answer", 8)]}]}},
        {"data": {"paragraphs": [{"context": "ctx two answer", "qas": [qa("q2", "answer", 8)]}]}},
        {"data": {"paragraphs": [{"context": "ctx three answer", "qas": [qa("q3", "answer", 10)]}]}},
    ]
    output = tmp_path / "processed"
    manifest = write_preprocessing(records, Tok(), output, source_length=30, target_length=4, seed=42)
    reread = __import__("json").loads((output / "manifest.json").read_text(encoding="utf-8"))
    rows = {name: [__import__("json").loads(line) for line in (output / f"{name}.jsonl").read_text().splitlines()]
            for name in ("train", "validation", "test")}
    assert reread == manifest
    assert manifest["total_records"] == 3 and manifest["total_qas"] == 4
    assert manifest["dropped"]["duplicate_qa"] == 1
    assert manifest["answer_start"]["correct"] == 4
    assert sum(len(value) for value in rows.values()) == manifest["retained_samples"] == 3
    for split, values in rows.items():
        assert len(values) == manifest["splits"][split]["samples"]
        assert len({r["context"] for r in values}) == manifest["splits"][split]["context_groups"]
    assert manifest["context_leakage"] is False
    assert sum(manifest["actual_split_ratios"].values()) == 1
    assert manifest["answer_start_status_total"] == sum(manifest["answer_start"].values())
    assert "Mutually exclusive" in manifest["answer_start_semantics"]
    assert "first non-empty answer" in manifest["answer_selection_policy"]


def tiny_records():
    return [{"data": {"paragraphs": [{"context": "context answer", "qas": [qa("q", "answer", 8)]}]}}]


def test_existing_nonempty_output_is_preserved(tmp_path):
    output = tmp_path / "processed"
    output.mkdir()
    marker = output / "user.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(SystemExit, match="Refusing to overwrite"):
        write_preprocessing(tiny_records(), Tok(), output, source_length=20, target_length=5)
    assert marker.read_text(encoding="utf-8") == "keep"


def test_generation_failure_removes_staging_and_preserves_existing_empty_output(tmp_path, monkeypatch):
    output = tmp_path / "processed"
    output.mkdir()
    original_write_text = Path.write_text

    def fail_jsonl(path, *args, **kwargs):
        if ".staging-" in str(path) and str(path).endswith("train.jsonl"):
            raise OSError("injected write failure")
        return original_write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_jsonl)
    with pytest.raises(OSError, match="injected"):
        write_preprocessing(tiny_records(), Tok(), output, source_length=20, target_length=5)
    assert output.is_dir() and list(output.iterdir()) == []
    assert not list(tmp_path.glob(".processed.staging-*"))


def test_publish_failure_restores_existing_empty_output(tmp_path, monkeypatch):
    output = tmp_path / "processed"
    output.mkdir()
    original_rename = Path.rename

    def fail_publish(path, target):
        target = Path(target)
        if ".staging-" in path.name and target == output:
            raise OSError("injected publish failure")
        return original_rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(OSError, match="injected publish"):
        write_preprocessing(tiny_records(), Tok(), output, source_length=20, target_length=5)
    assert output.is_dir() and list(output.iterdir()) == []
    assert not list(tmp_path.glob(".processed.staging-*"))
    assert not list(tmp_path.glob(".processed.backup-*"))
