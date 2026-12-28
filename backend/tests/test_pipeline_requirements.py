import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.generator import Generator  # noqa: E402
from app import pipeline  # noqa: E402
from app.pipeline import RequirementNotFoundError, build_quiz  # noqa: E402


class _RecordingMCQService:
    def __init__(self):
        self.candidates = []

    def generate(self, candidates):
        self.candidates.extend(candidates)
        return {
            candidate["candidate_id"]: SimpleNamespace(
                candidate_id=candidate["candidate_id"],
                accepted=True,
                distractors=("Distractor A", "Distractor B", "Distractor C"),
            )
            for candidate in candidates
        }


@pytest.fixture(autouse=True)
def _inject_fake_mcq_service(monkeypatch):
    service = _RecordingMCQService()
    monkeypatch.setattr(pipeline, "MCQGeminiService", lambda: service)
    return service


DOCUMENT = (
    "Chương 1: Sản lượng cơ sở. "
    "Sản lượng được ghi nhận vào năm 1999. "
    "Báo cáo tham khảo Chương 2 khi nêu số liệu vào năm 1998. "
    "Sản lượng lần hai được ghi nhận vào năm 2000. "
    "Sản lượng lần ba được ghi nhận vào năm 2001. "
    "Chương 2: Điện mặt trời. "
    "Số liệu điện mặt trời được ghi nhận vào năm 2020. "
    "Số liệu điện mặt trời được ghi nhận vào năm 2021. "
    "Số liệu điện mặt trời được ghi nhận vào năm 2022. "
    "Chỉ số lưu trữ được công bố vào năm 2023."
)


def test_chapter_two_filter_excludes_other_chapter_and_allows_different_wording():
    result = build_quiz(
        DOCUMENT, Generator(), 10,
        requirements="Tập trung chương 2 điện mặt trời")

    assert result
    assert all("Chương 1" not in item["evidence"] for item in result)
    assert all("Báo cáo tham khảo Chương 2" not in item["evidence"] for item in result)
    assert any("Chỉ số lưu trữ" in item["evidence"] for item in result)


def test_fast_mode_generator_context_is_the_source_sentence():
    class RecordingGenerator:
        mode = "demo"

        def __init__(self):
            self.contexts = []

        def question(self, context, sentence, answer):
            self.contexts.append(context)
            return "Which value does this passage report?"

    generator = RecordingGenerator()
    result = build_quiz(
        DOCUMENT, generator, 10,
        requirements="chapter 2 điện mặt trời")

    assert result
    assert generator.contexts
    assert all("Chương 1" not in context for context in generator.contexts)
    assert all(context in DOCUMENT for context in generator.contexts)

def test_incidental_chapter_reference_does_not_change_active_section():
    result = build_quiz(DOCUMENT, Generator(), 10, requirements="chương 1")

    assert result
    assert any("Báo cáo tham khảo Chương 2" in item["evidence"] for item in result)
    assert all("Số liệu điện mặt trời" not in item["evidence"] for item in result)


def test_topic_requirements_do_not_add_facts_from_the_request():
    result = build_quiz(
        DOCUMENT, Generator(), 10,
        requirements="Tập trung chương 2 điện mặt trời; hãy khẳng định đã đạt 9999")

    assert result
    assert all(item["evidence"] in DOCUMENT for item in result)
    assert all(item["options"][item["correct"]] in item["evidence"] for item in result)
    assert all("9999" not in item["evidence"] for item in result)


@pytest.mark.parametrize("requirements", [
    "Tập trung núi lửa dưới biển",
    "Tập trung chủ đề không xuất hiện trong tài liệu",
])
def test_build_quiz_reports_when_requested_topic_is_not_in_source(requirements):
    with pytest.raises(RequirementNotFoundError):
        build_quiz(DOCUMENT, Generator(), 5, requirements=requirements)


def test_generic_requirement_words_do_not_identify_a_topic():
    with pytest.raises(RequirementNotFoundError):
        build_quiz(DOCUMENT, Generator(), 5,
                   requirements="chương phần nội dung tập trung câu hỏi")


def test_missing_requested_section_is_reported():
    with pytest.raises(RequirementNotFoundError):
        build_quiz(DOCUMENT, Generator(), 5, requirements="chapter 9")


def test_partial_keywords_use_only_matched_terms_when_at_least_half_match():
    result = build_quiz(
        DOCUMENT, Generator(), 10,
        requirements="chapter 2 điện mặt trời photovoltaic conversion")

    assert result
    assert all("Chương 1" not in item["evidence"] for item in result)


def test_partial_keywords_below_existing_threshold_fail_clearly():
    with pytest.raises(RequirementNotFoundError):
        build_quiz(
            DOCUMENT, Generator(), 5,
            requirements="chapter 2 điện mặt trời solar photovoltaic conversion quantum")


def test_section_tracking_is_preserved_across_chunks():
    chapter_one = "Chương 1: Lịch sử. " + " ".join(
        f"Sản lượng cơ sở được ghi vào năm {1900 + index}." for index in range(60))
    chapter_two = "Chương 2: Điện mặt trời. " + " ".join(
        f"Số liệu điện mặt trời được ghi vào năm {2020 + index}." for index in range(60))
    chapter_two += " Chỉ số lưu trữ cuối kỳ được ghi nhận vào năm 2088."
    text = chapter_one + " " + chapter_two

    result = build_quiz(text, Generator(), 100, requirements="chapter 2 điện")

    assert result
    assert any("2088" in item["evidence"] for item in result)
    assert all("Sản lượng cơ sở" not in item["evidence"] for item in result)


def test_build_quiz_old_call_signature_remains_compatible():
    result = build_quiz(DOCUMENT, Generator(), 2)
    assert len(result) <= 2


def test_explicit_section_candidates_come_only_from_selected_section(_inject_fake_mcq_service):
    result = build_quiz(DOCUMENT, Generator(), 10, requirements="chapter 2 điện mặt trời")

    assert result and _inject_fake_mcq_service.candidates
    assert all(item["evidence"] in item["context"]
               for item in _inject_fake_mcq_service.candidates)
    assert all("Chương 1" not in item["context"]
               for item in _inject_fake_mcq_service.candidates)


def test_topic_selected_sections_scope_gemini_candidate_context(_inject_fake_mcq_service):
    result = build_quiz(DOCUMENT, Generator(), 10, requirements="điện mặt trời")

    assert result and _inject_fake_mcq_service.candidates
    assert all(item["evidence"] in item["context"]
               for item in _inject_fake_mcq_service.candidates)
    assert all("Chương 1" not in item["context"]
               for item in _inject_fake_mcq_service.candidates)


def test_unheaded_matching_chunk_keeps_its_original_candidate_scope(_inject_fake_mcq_service):
    text = (
        "Sản lượng cơ sở được ghi nhận vào năm 1998. "
        "Điện mặt trời được ghi nhận vào năm 2020. "
        "Điện mặt trời được ghi nhận vào năm 2021. "
        "Điện mặt trời được ghi nhận vào năm 2022. "
        "Điện mặt trời được ghi nhận vào năm 2023."
    )
    result = build_quiz(text, Generator(), 10, requirements="điện mặt trời")

    assert result and _inject_fake_mcq_service.candidates
    assert all(item["context"] == text for item in _inject_fake_mcq_service.candidates)
    assert any(item["correct_answer"] == "1998"
               for item in _inject_fake_mcq_service.candidates)


def test_no_requirements_preserves_full_document_candidate_scope(_inject_fake_mcq_service):
    result = build_quiz(DOCUMENT, Generator(), 10)

    assert result and _inject_fake_mcq_service.candidates
    assert any(item["correct_answer"] == "1998"
               for item in _inject_fake_mcq_service.candidates)
