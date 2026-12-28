import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quizgen.data import prepare_split, build_token_limited_input  # noqa: E402


class WordTokenizer:
    def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
        if isinstance(text, list):
            text = text[0]
        ids = text.split()
        if add_special_tokens:
            ids = ["<s>"] + ids + ["</s>"]
        return type("Encoding", (), {"input_ids": ids, "text": text,
                                      "to": lambda self, device: self})()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


def test_token_limited_input_retains_answer_and_respects_limit():
    tok = WordTokenizer()
    value = build_token_limited_input("one two three four five six", "six", tok, 8)
    assert "answer: six" in value
    assert len(tok(value).input_ids) <= 8


def test_long_answer_is_rejected():
    import pytest
    with pytest.raises(ValueError, match="answer exceeds"):
        build_token_limited_input("context", "one two three four", WordTokenizer(), 5)


@pytest.mark.parametrize("context,answer", [
    ("short context", "short"),
    (" ".join(["word"] * 100), "small"),
    (" ".join(["word"] * 80) + " target", "target"),
])
def test_context_cases_preserve_answer(context, answer):
    tok = WordTokenizer()
    result = build_token_limited_input(context, answer, tok, 12)
    assert "answer: " + answer in result
    assert len(tok(result).input_ids) <= 12


def test_answer_fits_exact_budget_and_exact_maximum_boundary():
    tok = WordTokenizer()
    answer = "one two three"
    minimum_length = len(tok("context: answer: " + answer).input_ids)
    result = build_token_limited_input("some context words", answer, tok, minimum_length)
    assert len(tok(result).input_ids) == minimum_length
    assert result == "context: answer: " + answer


def test_training_and_inference_use_same_input_policy():
    from app.generator import Generator
    tok = WordTokenizer()
    instance = Generator.__new__(Generator)
    instance.tokenizer, instance.source_length, instance.answer_first = tok, 9, False
    instance.device = "cpu"
    inference = instance._prepare_inputs("a b c d e f", "f")
    training = build_token_limited_input("a b c d e f", "f", tok, 9)
    assert inference.text == training


@pytest.mark.parametrize(("value", "expected"), [(None, True), ("1", True), ("0", False)])
def test_fast_mode_environment_defaults_and_parses_zero(monkeypatch, value, expected):
    from app.generator import fast_mode_enabled

    monkeypatch.delenv("MCQ_FAST_MODE", raising=False)
    if value is not None:
        monkeypatch.setenv("MCQ_FAST_MODE", value)
    assert fast_mode_enabled() is expected


def test_generator_batches_tokenization_and_generation_in_order(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from app.generator import Generator

    class BatchEncoding(dict):
        def to(self, _device):
            return self

    class BatchTokenizer:
        def __init__(self):
            self.batch = None

        def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
            if isinstance(text, list):
                self.batch = text
                return BatchEncoding(input_ids=text)
            ids = text.split()
            if add_special_tokens:
                ids = ["<s>"] + ids + ["</s>"]
            return SimpleNamespace(input_ids=ids, text=text, to=lambda _device: None)

        def decode(self, ids, skip_special_tokens=True):
            return ids[0]

    class BatchModel:
        def __init__(self):
            self.calls = []

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            return [[f"question-{index}"] for index in range(len(kwargs["input_ids"]))]

    tokenizer = BatchTokenizer()
    model = BatchModel()
    generator = Generator.__new__(Generator)
    generator.model = model
    generator.tokenizer = tokenizer
    generator.source_length = 32
    generator.answer_first = False
    generator.device = "cpu"
    monkeypatch.setitem(__import__("sys").modules, "torch",
                        SimpleNamespace(inference_mode=nullcontext))

    output = generator.questions([
        ("first evidence", "first evidence", "first"),
        ("second evidence", "second evidence", "second"),
    ])

    assert tokenizer.batch is not None and len(tokenizer.batch) == 2
    assert len(model.calls) == 1
    assert model.calls[0]["num_beams"] == 2
    assert output == ["question-0", "question-1"]

ROW = {"id": "1", "context": "Trường được thành lập năm 2006.",
       "question": "Trường được thành lập năm nào?",
       "answers": {"text": ["2006"]}, "is_impossible": False}


def test_keeps_valid_and_drops_bad_rows():
    rows = [ROW, ROW, {**ROW, "is_impossible": True},
            {**ROW, "answers": None}, {**ROW, "answers": {"text": ["1999"]}}]
    samples, dropped = prepare_split(rows)
    assert len(samples) == 1
    assert sum(dropped.values()) == 4
    assert samples[0]["input_text"].startswith("context:")


def test_answer_first():
    samples, _ = prepare_split([ROW], answer_first=True)
    assert samples[0]["input_text"].startswith("answer: 2006")
