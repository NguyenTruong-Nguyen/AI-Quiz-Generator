import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import answers, distractors, pipeline  # noqa: E402
from app.mcq_gemini import (  # noqa: E402
    MCQGeminiRequestError, MCQGeminiResponseError, MCQGeminiService,
)
from app.pipeline import build_quiz  # noqa: E402


class FakeGenerator:
    mode = "model"

    def __init__(self, question):
        self.question_text = question
        self.calls = []

    def question(self, context, sentence, answer):
        self.calls.append((context, sentence, answer))
        return self.question_text


class UniqueQuestionGenerator(FakeGenerator):
    def question(self, context, sentence, answer):
        self.calls.append((context, sentence, answer))
        return f"Which source value is described in candidate {len(self.calls)}?"


class FakeMCQService:
    def __init__(self, accepted=True, distractors=None, result_id=None, error=None,
                 reverse_order=False, reject_ids=None, on_generate=None):
        self.accepted = accepted
        self.distractors = tuple(distractors) if distractors is not None else None
        self.result_id = result_id
        self.error = error
        self.reverse_order = reverse_order
        self.reject_ids = set(reject_ids or ())
        self.on_generate = on_generate
        self.calls = []

    def generate(self, candidates):
        self.calls.append(candidates)
        if self.on_generate:
            self.on_generate(candidates)
        if self.error:
            raise self.error
        ordered = list(reversed(candidates)) if self.reverse_order else candidates
        results = {}
        for candidate in ordered:
            candidate_id = candidate["candidate_id"]
            result_id = self.result_id or candidate_id
            distractors = self.distractors or tuple(
                f"Wrong {candidate_id} {letter}" for letter in ("A", "B", "C"))
            results[result_id] = SimpleNamespace(
                candidate_id=result_id,
                accepted=self.accepted and candidate_id not in self.reject_ids,
                distractors=distractors,
            )
        return results


def test_pipeline_sends_exact_extracted_answer_and_generated_question(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda values: values.reverse())
    evidence = "Chỉ số lưu trữ được ghi nhận vào năm 2041."
    generator = FakeGenerator("Chỉ số lưu trữ được ghi nhận vào năm nào?")
    service = FakeMCQService()

    quiz = build_quiz(evidence, generator, 1, mcq_service=service)

    assert len(quiz) == 1
    assert generator.calls == [(evidence, evidence, "2041")]
    assert len(service.calls) == 1
    assert service.calls[0] == [{
        "candidate_id": "mcq-000000",
        "context": evidence,
        "evidence": evidence,
        "question": generator.question_text,
        "correct_answer": "2041",
        "answer_kind": "year",
    }]
    assert quiz[0]["options"][quiz[0]["correct"]] == "2041"
    assert len(quiz[0]["options"]) == 4
    assert len(set(quiz[0]["options"])) == 4
    assert quiz[0]["correct"] == 0


def test_candidate_ids_are_stable_across_generation_runs(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(
        answers, "extract",
        lambda sentence: [("2020", "year")] if "2020" in sentence else [("2021", "year")],
    )
    text = "First value was 2020. Second value was 2021."
    service = FakeMCQService()
    generator = FakeGenerator("Which value was recorded in this sentence?")

    build_quiz(text, generator, 2, mcq_service=service)
    first_ids = [candidate["candidate_id"] for call in service.calls for candidate in call]
    service.calls.clear()
    build_quiz(text, generator, 2, mcq_service=service)
    second_ids = [candidate["candidate_id"] for call in service.calls for candidate in call]

    assert first_ids == ["mcq-000000", "mcq-000001"]
    assert second_ids == first_ids
    assert [len(call) for call in service.calls] == [2]


def _prepare_year_candidates(monkeypatch, count):
    monkeypatch.setattr(
        answers, "extract",
        lambda sentence: [(sentence.rstrip(".").split()[-1], "year")],
    )
    return " ".join(f"Value {index} was recorded in year {2000 + index}."
                    for index in range(count))


@pytest.mark.parametrize(("count", "expected_calls"), [
    (1, 1), (5, 1), (6, 2), (10, 2), (11, 3), (20, 4),
])
def test_batch_size_five_produces_expected_request_count(monkeypatch, count, expected_calls):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("PASS", []))
    text = _prepare_year_candidates(monkeypatch, count)
    generator = UniqueQuestionGenerator("")
    generator.mode = "demo"
    prepared_count_at_first_request = []
    service = FakeMCQService(
        on_generate=lambda _candidates: prepared_count_at_first_request.append(len(generator.calls)))

    quiz = build_quiz(text, generator, count, mcq_service=service)

    assert len(quiz) == count
    assert len(service.calls) == expected_calls
    assert all(1 <= len(batch) <= 5 for batch in service.calls)
    assert sum(map(len, service.calls)) == count
    assert prepared_count_at_first_request == [
        min((index + 1) * pipeline._GEMINI_BATCH_SIZE, count)
        for index in range(expected_calls)
    ]


def test_question_generation_stops_when_first_batch_reaches_limit(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("PASS", []))
    text = _prepare_year_candidates(monkeypatch, 12)
    generator = UniqueQuestionGenerator("")
    generator.mode = "demo"
    service = FakeMCQService()

    quiz = build_quiz(text, generator, 5, mcq_service=service)

    assert len(quiz) == 5
    assert len(generator.calls) == 5
    assert [len(batch) for batch in service.calls] == [5]


def test_duplicate_answer_from_previous_batch_is_skipped_before_question_generation(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("PASS", []))

    def extract(sentence):
        year = sentence.rstrip(".").split()[-1]
        return [("2000" if year in {"2000", "2005"} else year, "year")]

    monkeypatch.setattr(answers, "extract", extract)
    text = " ".join(f"Value {index} was recorded in year {2000 + index}."
                    for index in range(6))
    generator = UniqueQuestionGenerator("")
    generator.mode = "demo"
    service = FakeMCQService()

    quiz = build_quiz(text, generator, 10, mcq_service=service)

    assert len(quiz) == 5
    assert len(generator.calls) == 5
    assert [candidate["candidate_id"] for candidate in service.calls[0]] == [
        f"mcq-{index:06d}" for index in range(5)]


def test_empty_questions_do_not_create_gemini_service(monkeypatch):
    monkeypatch.setattr(
        pipeline, "MCQGeminiService",
        lambda: pytest.fail("MCQGeminiService must not be created without a question"))
    text = _prepare_year_candidates(monkeypatch, 2)

    quiz = build_quiz(text, FakeGenerator(""), 2)

    assert quiz == []


def test_batch_timing_log_contains_durations_without_candidate_content(monkeypatch, caplog):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("PASS", []))
    monkeypatch.setattr(answers, "extract", lambda _sentence: [("2041", "year")])
    evidence = "Private evidence token was recorded in year 2041."
    generator = FakeGenerator("Private question token?")
    generator.mode = "demo"
    service = FakeMCQService()

    with caplog.at_level("INFO", logger=pipeline.__name__):
        build_quiz(evidence, generator, 1, mcq_service=service)

    assert "question_generation_ms=" in caplog.text
    assert "gemini_call_ms=" in caplog.text
    assert "Private evidence token" not in caplog.text
    assert "Private question token" not in caplog.text


def test_reversed_batch_result_order_keeps_each_candidate_mapping(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("PASS", []))
    text = _prepare_year_candidates(monkeypatch, 6)
    generator = UniqueQuestionGenerator("")
    generator.mode = "demo"
    service = FakeMCQService(reverse_order=True)

    quiz = build_quiz(text, generator, 6, mcq_service=service)

    expected_distractors = {
        candidate["correct_answer"]: {
            f"Wrong {candidate['candidate_id']} {letter}" for letter in ("A", "B", "C")
        }
        for batch in service.calls for candidate in batch
    }
    assert len(quiz) == 6
    for item in quiz:
        answer = item["options"][item["correct"]]
        assert set(item["options"]) - {answer} == expected_distractors[answer]


def test_candidate_rejection_does_not_discard_other_results_in_batch(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("PASS", []))
    text = _prepare_year_candidates(monkeypatch, 5)
    generator = UniqueQuestionGenerator("")
    generator.mode = "demo"
    service = FakeMCQService(reject_ids={"mcq-000001"})

    quiz = build_quiz(text, generator, 5, mcq_service=service)

    assert [len(batch) for batch in service.calls] == [5]
    assert len(quiz) == 4
    assert all(item["options"][item["correct"]] != "2001" for item in quiz)


def test_one_invalid_distractor_keeps_other_batch_candidates_usable(monkeypatch, caplog):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("PASS", []))
    text = _prepare_year_candidates(monkeypatch, 3)

    class FakeGeminiClient:
        def __init__(self):
            self.calls = 0

        def generate_json(self, _prompt):
            self.calls += 1
            return {"items": [
                {"candidate_id": "mcq-000000", "distractors": ["too", "few"],
                 "assessment": {
                     "decision": "accept", "question_grounded": True,
                     "distractors_compatible": True, "single_correct_answer": True,
                     "issues": [],
                 }},
                *[{
                    "candidate_id": f"mcq-{index:06d}",
                    "distractors": [f"alternative {index} A", f"alternative {index} B",
                                    f"alternative {index} C"],
                    "assessment": {
                        "decision": "accept", "question_grounded": True,
                        "distractors_compatible": True, "single_correct_answer": True,
                        "issues": [],
                    },
                } for index in (1, 2)],
            ]}

    gemini_client = FakeGeminiClient()
    generator = UniqueQuestionGenerator("")
    generator.mode = "demo"

    with caplog.at_level("INFO", logger=pipeline.__name__):
        quiz = build_quiz(
            text, generator, 3, mcq_service=MCQGeminiService(gemini_client))

    assert gemini_client.calls == 1
    assert len(quiz) == 2
    assert {item["options"][item["correct"]] for item in quiz} == {"2001", "2002"}
    assert "reason=distractor_invalid answer_kind=year count=1" in caplog.text


def test_service_mapping_with_wrong_candidate_id_cannot_create_an_mcq(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    evidence = "Chỉ số lưu trữ được ghi nhận vào năm 2041."
    service = FakeMCQService(result_id="another-candidate")

    with pytest.raises(MCQGeminiResponseError) as raised:
        build_quiz(
            evidence, FakeGenerator("Chỉ số lưu trữ được ghi nhận vào năm nào?"),
            1, mcq_service=service)

    assert raised.value.category == "response_mapping"
    assert raised.value.stage == "pipeline_mapping"
    assert raised.value.origin == "local_validation"
    assert raised.value.batch_size == 1


def test_rejected_gemini_assessment_skips_candidate(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    evidence = "Chỉ số lưu trữ được ghi nhận vào năm 2041."
    service = FakeMCQService(accepted=False)

    quiz = build_quiz(
        evidence, FakeGenerator("Chỉ số lưu trữ được ghi nhận vào năm nào?"),
        1, mcq_service=service)

    assert quiz == []
    assert len(service.calls) == 1


def test_pipeline_continues_after_individual_gemini_rejection(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("PASS", []))
    monkeypatch.setattr(
        answers, "extract",
        lambda sentence: [("2020", "year")] if "2020" in sentence else [("2021", "year")],
    )

    class RejectFirstService:
        def __init__(self):
            self.calls = []

        def generate(self, candidates):
            self.calls.append(candidates)
            rejected_id = self.calls[0][0]["candidate_id"]
            return {candidate["candidate_id"]: SimpleNamespace(
                candidate_id=candidate["candidate_id"],
                accepted=candidate["candidate_id"] != rejected_id,
                distractors=("Alternative A", "Alternative B", "Alternative C"),
            ) for candidate in candidates}

    service = RejectFirstService()
    generator = UniqueQuestionGenerator("")
    generator.mode = "demo"

    quiz = build_quiz(
        "First value was 2020. Second value was 2021.", generator, 1,
        mcq_service=service)

    assert [len(batch) for batch in service.calls] == [1, 1]
    assert len(quiz) == 1
    assert quiz[0]["options"][quiz[0]["correct"]] == "2021"


@pytest.mark.parametrize("distractors", [
    ("2001", "2002"),
    ("2001", "", "2003"),
    ("2001", "2001", "2003"),
])
def test_malformed_service_result_cannot_create_an_mcq(monkeypatch, distractors):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    evidence = "Chỉ số lưu trữ được ghi nhận vào năm 2041."
    service = FakeMCQService(distractors=distractors)

    quiz = build_quiz(
        evidence, FakeGenerator("Chỉ số lưu trữ được ghi nhận vào năm nào?"),
        1, mcq_service=service)

    assert quiz == []


def test_gemini_service_failure_propagates_without_old_distractor_fallback(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(distractors, "make", lambda *_args: pytest.fail("old distractors used"))
    error = MCQGeminiRequestError("Gemini MCQ request failed.")
    service = FakeMCQService(error=error)
    evidence = "Chỉ số lưu trữ được ghi nhận vào năm 2041."

    with pytest.raises(MCQGeminiRequestError) as raised:
        build_quiz(
            evidence, FakeGenerator("Chỉ số lưu trữ được ghi nhận vào năm nào?"),
            1, mcq_service=service)

    assert raised.value is error


def test_later_batch_failure_raises_instead_of_returning_partial_quiz(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("PASS", []))
    text = _prepare_year_candidates(monkeypatch, 6)
    generator = UniqueQuestionGenerator("")
    generator.mode = "demo"

    class FailSecondBatch(FakeMCQService):
        def generate(self, candidates):
            if self.calls:
                self.calls.append(candidates)
                raise MCQGeminiRequestError("second batch failed")
            return super().generate(candidates)

    service = FailSecondBatch()

    with pytest.raises(MCQGeminiRequestError, match="second batch failed"):
        build_quiz(text, generator, 6, mcq_service=service)

    assert [len(batch) for batch in service.calls] == [5, 1]


def test_distractors_make_is_not_called_by_pipeline(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(distractors, "make", lambda *_args: pytest.fail("old distractors used"))
    evidence = "Chỉ số lưu trữ được ghi nhận vào năm 2041."

    quiz = build_quiz(
        evidence, FakeGenerator("Chỉ số lưu trữ được ghi nhận vào năm nào?"),
        1, mcq_service=FakeMCQService())

    assert len(quiz) == 1


def test_validator_failure_drops_candidate(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("FAIL", ["invalid question"]))
    evidence = "Chỉ số lưu trữ được ghi nhận vào năm 2041."

    quiz = build_quiz(
        evidence, FakeGenerator("Chỉ số lưu trữ được ghi nhận vào năm nào?"),
        1, mcq_service=FakeMCQService())

    assert quiz == []


def test_multiple_answer_warning_drops_candidate(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    warning = "có thể có nhiều đáp án đúng"
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("WARNING", [warning]))
    evidence = "Chỉ số lưu trữ được ghi nhận vào năm 2041."

    quiz = build_quiz(
        evidence, FakeGenerator("Chỉ số lưu trữ được ghi nhận vào năm nào?"),
        1, mcq_service=FakeMCQService())

    assert quiz == []


def test_failed_question_is_not_replaced_after_distractors_are_generated(monkeypatch):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("FAIL", ["question mismatch"]))
    evidence = "Chỉ số lưu trữ được ghi nhận vào năm 2041."
    original_question = "Unrelated generated question?"
    service = FakeMCQService()

    quiz = build_quiz(evidence, FakeGenerator(original_question), 1, mcq_service=service)

    assert quiz == []
    assert service.calls[0][0]["question"] == original_question
    assert len(service.calls) == 1


def test_empty_question_is_skipped_before_gemini_request():
    evidence = "Chỉ số lưu trữ được ghi nhận vào năm 2041."
    service = FakeMCQService()

    quiz = build_quiz(evidence, FakeGenerator("  "), 1, mcq_service=service)

    assert quiz == []
    assert service.calls == []


def test_fast_mode_definition_uses_template_and_other_candidates_batch_with_source_context(
        monkeypatch):
    monkeypatch.delenv("MCQ_FAST_MODE", raising=False)
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    validation_contexts = []
    monkeypatch.setattr(pipeline, "validate", lambda _item, context, *_args:
                        (validation_contexts.append(context) or "PASS", []))

    class BatchGenerator:
        mode = "demo"

        def __init__(self):
            self.jobs = None

        def questions(self, candidates, fast_mode=True):
            self.jobs = list(candidates)
            return ["Which year is stated?"] * len(self.jobs)

        def question(self, *_args):
            pytest.fail("fast mode should use batched inference")

    text = ("Biogas: a gas mixture produced from organic matter. "
            "Solar capacity reached 2020 units.")
    monkeypatch.setattr(answers, "extract", lambda sentence: (
        [("Biogas", "phrase")] if sentence.startswith("Biogas") else [("2020", "number")]))
    generator = BatchGenerator()
    service = FakeMCQService()

    quiz = build_quiz(text, generator, 2, mcq_service=service)

    assert len(quiz) == 2
    assert generator.jobs == [("Solar capacity reached 2020 units.",
                               "Solar capacity reached 2020 units.", "2020")]
    assert service.calls[0][0]["question"] == (
        "Thuật ngữ nào được định nghĩa là «a gas mixture produced from organic matter.»?")
    assert all(context == text for context in validation_contexts)
    assert all(candidate["context"] == text for candidate in service.calls[0])


def test_failed_or_empty_batch_outputs_skip_only_the_affected_candidates(monkeypatch):
    monkeypatch.delenv("MCQ_FAST_MODE", raising=False)
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("PASS", []))
    text = _prepare_year_candidates(monkeypatch, 3)

    class PartialGenerator:
        mode = "demo"

        def questions(self, candidates, fast_mode=True):
            assert len(candidates) == 3
            return ["Which value is stated?", RuntimeError("private"), "   "]

        def question(self, *_args):
            pytest.fail("pipeline should not retry correctly aligned per-row results")

    service = FakeMCQService()
    result = build_quiz(text, PartialGenerator(), 3, mcq_service=service)

    assert len(result) == 1
    assert len(service.calls) == 1 and len(service.calls[0]) == 1
    assert result[0]["evidence"].endswith("2000.")


def test_deadline_keeps_completed_batch_and_starts_no_next_batch(monkeypatch):
    monkeypatch.delenv("MCQ_FAST_MODE", raising=False)
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    monkeypatch.setattr(pipeline, "validate", lambda *_args: ("PASS", []))
    text = _prepare_year_candidates(monkeypatch, 6)
    generator = UniqueQuestionGenerator("")
    generator.mode = "demo"
    service = FakeMCQService()
    ticks = iter([100.0, 100.0, 341.0, 341.0])
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: next(ticks))

    quiz = build_quiz(text, generator, 6, mcq_service=service)

    assert len(quiz) == 5
    assert quiz.timed_out is True
    assert (quiz.requested, quiz.generated, quiz.missing) == (6, 5, 1)
    assert len(service.calls) == 1


def test_rejection_logs_are_grouped_and_exclude_candidate_content(monkeypatch, caplog):
    monkeypatch.setattr(pipeline.random, "shuffle", lambda values: None)
    monkeypatch.setattr(
        answers, "extract",
        lambda sentence: [(sentence.rstrip(".").split()[-1], "year")],
    )
    validation_results = iter([
        ("FAIL", ["cÃ¢u há»i khÃ´ng khá»›p evidence"]),
        ("WARNING", [pipeline._MULTIPLE_ANSWER_WARNING]),
    ])
    monkeypatch.setattr(pipeline, "validate", lambda *_args: next(validation_results))

    class MixedResultService:
        def generate(self, candidates):
            results = {}
            for index, candidate in enumerate(candidates):
                if index == 0:
                    results[candidate["candidate_id"]] = SimpleNamespace(
                        candidate_id=candidate["candidate_id"], accepted=False,
                        distractors=("PRIVATE_DISTRACTOR", "Other B", "Other C"),
                        assessment=SimpleNamespace(
                            question_grounded=False, distractors_compatible=True,
                            single_correct_answer=False, issues=("PRIVATE ISSUE",)))
                elif index == 1:
                    results[candidate["candidate_id"]] = SimpleNamespace(
                        candidate_id=candidate["candidate_id"], accepted=True,
                        distractors=("PRIVATE_DISTRACTOR",))
                else:
                    results[candidate["candidate_id"]] = SimpleNamespace(
                        candidate_id=candidate["candidate_id"], accepted=True,
                        distractors=("PRIVATE_DISTRACTOR A", "PRIVATE_DISTRACTOR B",
                                     "PRIVATE_DISTRACTOR C"))
            return results

    evidence = "Private evidence token was recorded in year 2000. " + " ".join(
        f"Private evidence token was recorded in year {2000 + index}."
        for index in range(1, 4))
    generator = UniqueQuestionGenerator("PRIVATE question token?")
    generator.mode = "demo"

    with caplog.at_level("INFO", logger=pipeline.__name__):
        build_quiz(evidence, generator, 4, mcq_service=MixedResultService())

    logs = caplog.text
    assert "reason=gemini_not_accepted answer_kind=year count=1" in logs
    assert "failed_criteria=question_grounded,single_correct_answer" in logs
    assert "reason=invalid_distractors answer_kind=year count=1" in logs
    assert "reason=validator_fail answer_kind=year count=1" in logs
    assert "validator_reasons=cÃ¢u há»i khÃ´ng khá»›p evidence" in logs
    assert f"reason=multiple_answer_warning answer_kind=year count=1" in logs
    for private_value in (
        "Private evidence token", "PRIVATE question token", "PRIVATE_DISTRACTOR",
        "PRIVATE ISSUE", "2000",
    ):
        assert private_value not in logs
