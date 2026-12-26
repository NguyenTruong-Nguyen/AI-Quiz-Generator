from pathlib import Path

import requests
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
ESSAY = {"questions": [{
    "question": "Explain the result.", "reference_answer": "The result is 42.",
    "key_points": ["Result", "42"],
    "evidence": [{"source_id": "txt-par0001", "source_filename": "notes.txt",
                  "page_number": None, "paragraph_number": 1, "line_start": 1,
                  "line_end": 2, "quote": "The result is 42."}],
}]}
GRADE = {"status": "correct", "correct_content": ["Result", "42"],
         "missing_or_incorrect": [], "reference_answer": "The result is 42.",
         "feedback": "Good answer.", "suggestions": [],
         "evidence": [{"source_id": "txt-par0001", "source_filename": "notes.txt",
                       "page_number": None, "paragraph_number": 1, "line_start": 1,
                       "line_end": 2, "quote": "The result is 42."}]}
QUIZ = {"id": "quiz-1", "mode": "demo", "questions": [{
    "question": "When was the school founded?", "options": ["2006", "2007", "2008", "2009"],
    "warnings": [],
}]}
QUIZ_RESULT = {"score": 1, "total": 1, "results": [{
    "is_correct": True, "correct": 0, "explanation": "Correct.", "evidence": "Source evidence."}]}


class FakeResponse:
    ok = True
    headers = {"content-type": "application/json"}

    def __init__(self, value):
        self.value = value

    def json(self):
        return self.value


class FakeErrorResponse(FakeResponse):
    ok = False


def run_app():
    return AppTest.from_file(str(APP_PATH)).run()


def select_essay_and_upload(at):
    at.radio[0].set_value("Tự luận")
    at.file_uploader[0].set_value(("notes.txt", b"source content", "text/plain"))
    return at.run()


def test_essay_generate_and_grade_use_mock_api_and_qualitative_response(monkeypatch):
    calls = []

    def mock_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse(ESSAY if url.endswith("/essay/generate") else GRADE)

    monkeypatch.setattr(requests, "post", mock_post)
    at = select_essay_and_upload(run_app())
    next(button for button in at.button if button.label == "T\u1ea1o \u0111\u1ec1 t\u1ef1 lu\u1eadn").click().run()
    assert len(calls) == 1 and calls[0][0].endswith("/essay/generate")
    assert calls[0][1]["params"] == {"count": 3, "difficulty": "easy"}
    assert calls[0][1]["files"] == {"file": ("notes.txt", b"source content")}
    assert any("Explain the result." in element.value for element in at.markdown)
    assert any("The result is 42." in element.value for element in at.markdown)
    assert any("Result" in element.value for element in at.markdown)

    at.text_area[0].set_value("The result is 42.").run()
    next(button for button in at.button if button.label == "\u0110\u00e1nh gi\u00e1 c\u00e2u tr\u1ea3 l\u1eddi").click().run()
    assert len(calls) == 2 and calls[1][0].endswith("/essay/grade")
    assert calls[1][1]["data"] == {
        "question": "Explain the result.", "answer": "The result is 42.",
        "reference_answer": "The result is 42.", "key_points": '["Result", "42"]',
    }
    assert calls[1][1]["files"] == {"file": ("notes.txt", b"source content")}
    assert any("Good answer." in str(element.value) for element in at.markdown)
    assert any("\u0110\u00fang v\u00e0 \u0111\u1ea7y \u0111\u1ee7" in element.value for element in at.success)


def test_api_failure_is_shown_without_repeating_request(monkeypatch):
    calls = []

    def failed_post(url, **_kwargs):
        calls.append(url)
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "post", failed_post)
    at = select_essay_and_upload(run_app())
    next(button for button in at.button if button.label == "Tạo đề tự luận").click().run()
    assert len(calls) == 1
    assert any("Không kết nối được backend" in element.value for element in at.error)


def test_gemini_backend_error_detail_is_shown(monkeypatch):
    calls = []

    def failed_post(url, **_kwargs):
        calls.append(url)
        return FakeErrorResponse({"detail": "Gemini đang giới hạn số request. Vui lòng thử lại sau."})

    monkeypatch.setattr(requests, "post", failed_post)
    at = select_essay_and_upload(run_app())
    next(button for button in at.button if button.label == "Tạo đề tự luận").click().run()
    assert len(calls) == 1
    assert any("Gemini đang giới hạn số request" in element.value for element in at.error)


def test_mode_switch_preserves_quiz_and_uploaded_file(monkeypatch):
    calls = []

    def mock_post(url, **_kwargs):
        calls.append(url)
        return FakeResponse(QUIZ_RESULT if url.endswith("/grade") else QUIZ)

    monkeypatch.setattr(requests, "post", mock_post)
    at = run_app()
    at.file_uploader[0].set_value(("notes.txt", b"source content", "text/plain"))
    at.run()
    next(button for button in at.button if button.label == "Tạo câu hỏi").click().run()
    assert at.session_state["quiz"] == QUIZ
    assert len(calls) == 1 and calls[0].endswith("/quiz")
    at.radio[1].set_value(0).run()
    next(button for button in at.button if button.label == "Nộp bài").click().run()
    assert at.session_state["result"] == QUIZ_RESULT
    assert len(calls) == 2 and calls[1].endswith("/quiz/quiz-1/grade")

    at.radio[0].set_value("Tự luận").run()
    assert at.session_state["quiz"] == QUIZ
    assert at.session_state["result"] == QUIZ_RESULT
    assert at.file_uploader[0].value is not None
    at.radio[0].set_value("Trắc nghiệm").run()
    assert at.session_state["quiz"] == QUIZ
    assert at.session_state["result"] == QUIZ_RESULT
    assert any("When was the school founded?" in element.label for element in at.radio)
    assert len(calls) == 2


def test_mode_switch_preserves_essay_draft(monkeypatch):
    calls = []

    def mock_post(url, **_kwargs):
        calls.append(url)
        return FakeResponse(ESSAY)

    monkeypatch.setattr(requests, "post", mock_post)
    at = select_essay_and_upload(run_app())
    next(button for button in at.button if button.label == "Tạo đề tự luận").click().run()
    answer = "Draft that should survive switching modes."
    at.text_area[0].set_value(answer).run()
    draft_key = (at.session_state["essay_run_id"], 0)
    assert at.session_state["essay_drafts"][draft_key] == answer

    at.radio[0].set_value("Trắc nghiệm").run()
    assert at.session_state["essay_drafts"][draft_key] == answer
    at.radio[0].set_value("Tự luận").run()
    assert at.text_area[0].value == answer
    assert len(calls) == 1


def test_new_essay_generation_uses_fresh_answer_state(monkeypatch):
    calls = []

    def mock_post(url, **_kwargs):
        calls.append(url)
        return FakeResponse(ESSAY)

    monkeypatch.setattr(requests, "post", mock_post)
    at = select_essay_and_upload(run_app())
    next(button for button in at.button if button.label == "Tạo đề tự luận").click().run()
    at.text_area[0].set_value("Draft from the first essay.").run()
    next(button for button in at.button if button.label == "Tạo đề tự luận").click().run()
    assert len([url for url in calls if url.endswith("/essay/generate")]) == 2
    assert at.text_area[0].value == ""
