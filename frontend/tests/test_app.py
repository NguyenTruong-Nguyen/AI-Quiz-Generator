from pathlib import Path
import re

import requests
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
MCQ = {
    "question": "When was the observatory founded?",
    "options": ["2001", "2004", "2007", "2010"],
    "warnings": [],
    "selected_answer_index": None,
    "is_correct": None,
}
ESSAY = {
    "question_id": "essay-1",
    "question": "Explain the observatory's purpose.",
}


def quiz_response(quiz_id="quiz-1", mcq=None, essay=None):
    mcq = [dict(MCQ)] if mcq is None else mcq
    essay = [dict(ESSAY)] if essay is None else essay
    return {
        "id": quiz_id,
        "mode": "demo",
        "mcq_questions": mcq,
        "essay_questions": essay,
        "counts": {"mcq": len(mcq), "essay": len(essay)},
    }


def answer_response(index, correct=True):
    return {
        "is_correct": correct,
        "correct_answer": "2004",
        "correct_answer_index": 1,
        "explanation": None,
        "source_evidence": "The observatory was founded in 2004.",
    }


GRADE = {
    "status": "partially_correct",
    "correct_content": ["It supports astronomy research."],
    "missing_or_incorrect": ["The source also describes its education role."],
    "reference_answer": "It supports research and education.",
    "feedback": "Your answer includes one supported idea.",
    "suggestions": ["Include the education role."],
    "evidence": [{
        "source_id": "txt-par0001",
        "source_filename": "notes.txt",
        "page_number": None,
        "paragraph_number": 1,
        "line_start": 1,
        "line_end": 2,
        "quote": "The observatory supports research and education.",
    }],
}


class FakeResponse:
    def __init__(self, value, *, ok=True, valid_json=True, status_code=400):
        self.value = value
        self.ok = ok
        self.valid_json = valid_json
        self.status_code = status_code

    def json(self):
        if not self.valid_json:
            raise ValueError("not json")
        return self.value


def run_app():
    return AppTest.from_file(str(APP_PATH)).run()


def continue_to_setup(at):
    if at.session_state.page == "intro":
        next(button for button in at.button
             if button.label == "Bắt đầu không gian AI").click().run()
    return at


def upload(at, name="notes.txt"):
    at = continue_to_setup(at)
    at.file_uploader[0].set_value((name, b"source text", "text/plain"))
    return at.run()


def configure_counts(at, mcq, essay):
    at.number_input[0].set_value(mcq)
    at.number_input[1].set_value(essay)
    return at


def essay_box(at):
    return next(widget for widget in at.text_area if widget.key.startswith("essay-"))


def test_global_css_uses_streamlit_html_and_current_widget_selectors():
    source = APP_PATH.read_text(encoding="utf-8")

    assert "STREAMLIT_CSS =" in source
    assert "st.html(STREAMLIT_CSS)" in source
    assert source.index("st.html(STREAMLIT_CSS)") < source.index("def _init_state")
    assert '[data-testid="stVerticalBlock"]' in source
    assert '[data-testid="stBaseButton-primary"]' in source
    assert '[data-testid="stBaseButton-secondary"]' in source
    assert '[data-testid="stTextAreaRootElement"]' in source
    assert '[data-testid="stNumberInputContainer"]' in source
    assert '[data-testid="stFileUploaderDropzone"]' in source
    assert '[data-testid="stProgressBarTrack"] > div' in source
    assert ".st-key-setup-card" in source
    assert '[class*="st-key-history-card-"]' in source
    assert "#5145E5" in source
    assert "#7C3AED" in source
    assert "#06B6D4" in source
    assert ".history-progress-label" in source
    assert ".empty-state" in source
    assert '[data-testid="stVerticalBlockBorderWrapper"]' not in source


def generation_post(response=None, *, quiz_id="quiz-1"):
    response = response or quiz_response(quiz_id=quiz_id)
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse(response)

    return calls, post


def test_initial_two_column_ui_and_welcome_state():
    at = run_app()

    assert not at.exception
    assert at.session_state.page == "intro"
    assert any(button.label == "AI Quiz Generator" for button in at.button)
    feature_markup = " ".join(element.value for element in at.markdown)
    assert all(title in feature_markup for title in (
        "Trắc nghiệm", "Tự luận &amp; phản hồi AI", "Evidence Grounding"))
    assert all("ViT5" not in element.value for element in at.markdown)
    assert not at.file_uploader and not at.number_input
    at = continue_to_setup(at)
    at.run()
    assert at.session_state.page == "setup"
    assert len(at.file_uploader) == 1
    assert len(at.number_input) == 2
    assert all("ViT5" not in item.value for item in at.caption)
    setup_markup = " ".join(element.value for element in at.markdown)
    assert "**Trắc nghiệm**" in setup_markup
    assert "**Tự luận**" in setup_markup
    at.run()
    assert at.session_state.page == "setup"
    assert not any(button.label == "Bắt đầu không gian AI" for button in at.button)


def test_generate_mcq_only_uses_unified_endpoint_and_preserves_configuration(monkeypatch):
    calls, post = generation_post(quiz_response(mcq=[dict(MCQ)], essay=[]))
    monkeypatch.setattr(requests, "post", post)
    at = run_app()
    at = upload(at)
    at.text_area[0].set_value("Focus on the founding date.")
    configure_counts(at, 1, 0)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()

    assert len(calls) == 1 and calls[0][0].endswith("/quiz/generate")
    assert calls[0][1]["data"] == {
        "mcq_count": 1, "essay_count": 0, "requirements": "Focus on the founding date."}
    assert calls[0][1]["files"]["file"] == ("notes.txt", b"source text")
    assert at.session_state.quiz["counts"] == {"mcq": 1, "essay": 0}
    assert at.file_uploader[0].value is not None
    assert at.session_state.requirements == "Focus on the founding date."


def test_generate_essay_only(monkeypatch):
    calls, post = generation_post(quiz_response(mcq=[], essay=[dict(ESSAY)]))
    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 0, 1)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()

    assert len(calls) == 1 and calls[0][0].endswith("/quiz/generate")
    assert calls[0][1]["data"]["mcq_count"] == 0
    assert calls[0][1]["data"]["essay_count"] == 1
    assert at.session_state.quiz["essay_questions"] == [ESSAY]


def test_generate_mixed_quiz_in_one_request(monkeypatch):
    calls, post = generation_post(quiz_response())
    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 2, 1)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()

    assert len(calls) == 1
    assert calls[0][0].endswith("/quiz/generate")
    assert calls[0][1]["data"]["mcq_count"] == 2
    assert calls[0][1]["data"]["essay_count"] == 1


def test_timed_out_mcq_shows_partial_counts_and_preserves_essay(monkeypatch):
    response = quiz_response(mcq=[dict(MCQ)], essay=[dict(ESSAY)])
    response["mcq_generation"] = {
        "requested": 2, "generated": 1, "missing": 1, "timed_out": True,
    }
    _calls, post = generation_post(response)
    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 2, 1)
    at.run()
    next(button for button in at.button if button.key == "generate_quiz").click().run()

    warning = " ".join(item.value for item in at.warning)
    assert "1/2" in warning and "1" in warning
    assert len(at.tabs) == 2


@pytest.mark.parametrize("mode,expected", [("demo", "Demo"), ("model", "ViT5")])
def test_mcq_model_label_uses_only_backend_confirmed_mode(monkeypatch, mode, expected):
    response = quiz_response(mcq=[dict(MCQ)], essay=[])
    response["mode"] = mode
    _calls, post = generation_post(response)
    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 1, 0)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()

    assert any(expected in item.value for item in at.caption)
    if mode == "demo":
        assert all("ViT5" not in item.value for item in at.caption)
        assert any(item.value == "Demo" for item in at.caption)


def test_workspace_header_history_count_comes_from_session_state(monkeypatch):
    _calls, post = generation_post(quiz_response(mcq=[dict(MCQ)], essay=[]))
    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    assert any(button.label.endswith("Lịch sử phiên · 0") for button in at.button)
    configure_counts(at, 1, 0)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()

    assert at.session_state.quiz_history
    assert any(button.label.endswith("Lịch sử phiên · 1") for button in at.button)
    assert any(button.label == "Workspace" for button in at.button)


def test_header_navigation_routes_and_active_style_are_bound_to_page_state():
    at = run_app()
    nav_buttons = {button.key: button.label for button in at.button
                   if button.key in {"nav-intro", "nav-workspace", "nav-history"}}
    assert nav_buttons == {
        "nav-intro": "AI Quiz Generator",
        "nav-workspace": "Workspace",
        "nav-history": "Lịch sử phiên · 0",
    }
    assert any("brand-lockup" in item.value and "workspace-chip" in item.value
               for item in at.markdown)

    next(button for button in at.button if button.key == "nav-workspace").click().run()
    assert at.session_state.page == "setup"
    next(button for button in at.button if button.key == "nav-intro").click().run()
    assert at.session_state.page == "intro"
    next(button for button in at.button if button.key == "nav-history").click().run()
    assert at.session_state.page == "history"

    source = APP_PATH.read_text(encoding="utf-8")
    assert 'type="primary" if active_page == "intro" else "secondary"' in source
    assert 'type="primary" if active_workspace else "secondary"' in source
    assert 'type="primary" if active_page == "history" else "secondary"' in source
    assert "@media (max-width: 800px)" in source
    assert "flex:1 1 100% !important" in source
    assert "<a href" not in source.lower()
    assert "<script" not in source.lower()


def test_navigation_preserves_quiz_and_all_user_state_without_regeneration(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/quiz/generate"):
            return FakeResponse(quiz_response())
        if url.endswith("/answer"):
            return FakeResponse(answer_response(0))
        return FakeResponse(GRADE)

    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app(), name="study.pdf")
    at.text_area[0].set_value("Focus on chapter 2.").run()
    configure_counts(at, 1, 1)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()
    assert at.session_state.page == "quiz"
    at.radio[0].set_value(1).run()
    answer = "The observatory supports research."
    essay_box(at).set_value(answer).run()
    next(button for button in at.button if button.label == "Nộp và nhận xét").click().run()
    calls_before_navigation = list(calls)

    next(button for button in at.button if button.key == "nav-history").click().run()
    assert at.session_state.page == "history"
    assert len(at.session_state.quiz_history) == 1
    next(button for button in at.button if button.key == "nav-workspace").click().run()

    assert at.session_state.page == "quiz"
    assert at.session_state.quiz["id"] == "quiz-1"
    assert at.session_state.mcq_states[0]["selected_answer_index"] == 1
    assert at.session_state.mcq_feedback[0]["response"] == answer_response(0)
    assert at.session_state.essay_drafts["quiz-1:essay-1"] == answer
    assert "quiz-1:essay-1" in at.session_state.essay_results

    next(button for button in at.button if button.key == "nav-intro").click().run()
    assert at.session_state.page == "intro"
    assert at.session_state.uploaded_file_name == "study.pdf"
    assert at.session_state.uploaded_file_bytes == b"source text"
    assert at.session_state.requirements == "Focus on chapter 2."
    assert at.session_state.mcq_count == 1 and at.session_state.essay_count == 1
    assert at.session_state.quiz["id"] == "quiz-1"
    assert at.session_state.mcq_states[0]["selected_answer_index"] == 1
    assert at.session_state.essay_drafts["quiz-1:essay-1"] == answer
    assert "quiz-1:essay-1" in at.session_state.essay_results

    next(button for button in at.button if button.key == "nav-workspace").click().run()
    assert at.session_state.page == "quiz"
    assert len(at.session_state.quiz_history) == 1
    assert calls == calls_before_navigation


def test_empty_workspace_shows_exactly_four_setup_steps():
    at = upload(run_app())

    empty_markup = " ".join(element.value for element in at.markdown)
    expected_steps = (
        "Tải tài liệu PDF hoặc TXT.",
        "Nhập yêu cầu hoặc nội dung mong muốn.",
        "Chọn số câu trắc nghiệm và tự luận.",
        "Nhấn nút Tạo bài kiểm tra.",
    )
    assert all(empty_markup.count(step) == 1 for step in expected_steps)
    assert empty_markup.count("empty-step-number") == 4


def _relative_luminance(hex_color):
    channels = [int(hex_color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [channel / 12.92 if channel <= 0.04045
              else ((channel + 0.055) / 1.055) ** 2.4 for channel in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast_ratio(foreground, background):
    lighter, darker = sorted(
        (_relative_luminance(foreground), _relative_luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def test_secondary_text_color_meets_wcag_aa_on_ui_surfaces():
    css = APP_PATH.read_text(encoding="utf-8")
    match = re.search(r"--text-secondary:\s*(#[0-9A-Fa-f]{6})", css)

    assert match, "A shared secondary text color must be defined in the app CSS."
    secondary = match.group(1)
    assert all(_contrast_ratio(secondary, background) >= 4.5 for background in (
        "#FFFFFF", "#F4F7FF", "#F7F9FF"))


def test_upload_limit_is_not_repeated_in_helper_caption():
    at = continue_to_setup(run_app())

    assert all("5 MB" not in item.value for item in at.caption)
    source = APP_PATH.read_text(encoding="utf-8")
    assert "max_upload_size=5" in source


def test_intro_history_cta_opens_empty_session_history():
    at = run_app()
    next(button for button in at.button if button.label == "Xem lịch sử phiên").click().run()

    assert at.session_state.page == "history"
    assert any("Chưa có phiên làm việc nào" in item.value for item in at.subheader)
    assert any(button.label == "Tạo bài kiểm tra đầu tiên" for button in at.button)


def test_dynamic_html_is_escaped_and_api_content_uses_safe_streamlit_renderers():
    source = APP_PATH.read_text(encoding="utf-8")

    assert 'safe_title = html.escape("AI Quiz Generator")' in source
    assert 'f\'<span>{safe_title}</span><span class="workspace-chip">✦ Workspace</span></div>\'' in source
    assert "safe_title = html.escape(title)" in source
    assert "safe_description = html.escape(description)" in source
    assert 'st.markdown(f"**Câu {index + 1}. {question[\'question\']}**")' in source
    assert 'st.markdown("> " + quote.replace("\\n", "\\n> "))' in source


def test_setup_uses_two_columns_and_guide_disappears_after_generation(monkeypatch):
    calls, post = generation_post(quiz_response())
    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    assert any("Sẵn sàng tạo bài kiểm tra!" in element.value for element in at.markdown)

    configure_counts(at, 1, 1)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()

    assert len(calls) == 1
    assert at.session_state.page == "quiz"
    assert any("Đã trả lời 0/2 câu" in item.value for item in at.caption)
    assert any("Trắc nghiệm · 1" in item.label for item in at.tabs)
    assert not any("Sẵn sàng tạo bài kiểm tra!" in item.value for item in at.markdown)


def test_generation_failure_keeps_setup_form_and_guide(monkeypatch):
    def failed_post(*_args, **_kwargs):
        return FakeResponse({"detail": "Tài liệu chưa đủ nội dung."}, ok=False)

    monkeypatch.setattr(requests, "post", failed_post)
    at = upload(run_app())
    at.text_area[0].set_value("Tập trung vào chương 2.")
    configure_counts(at, 2, 1)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()

    assert at.session_state.page == "setup"
    assert at.session_state.uploaded_file_bytes == b"source text"
    assert at.session_state.requirements == "Tập trung vào chương 2."
    assert at.session_state.mcq_count == 2 and at.session_state.essay_count == 1
    assert any("Tài liệu chưa đủ nội dung." in item.value for item in at.error)
    assert any("Sẵn sàng tạo bài kiểm tra!" in item.value for item in at.markdown)


def test_history_empty_and_back_to_setup_are_in_session_navigation():
    at = continue_to_setup(run_app())
    next(button for button in at.button if button.label.startswith("Lịch sử phiên")).click().run()

    assert at.session_state.page == "history"
    assert any("Lịch sử phiên" in item.value for item in at.html)
    assert any("Chưa có phiên làm việc nào" in item.value for item in at.subheader)
    assert any("Lịch sử chỉ được lưu trong phiên làm việc hiện tại" in item.value
               for item in at.caption)
    next(button for button in at.button if button.key == "nav-workspace").click().run()

    assert at.session_state.page == "setup"
    assert len(at.file_uploader) == 1


def test_uploaded_file_and_form_values_survive_history_navigation():
    at = upload(run_app(), name="study.pdf")
    at.text_area[0].set_value("Focus on chapter 2.")
    configure_counts(at, 4, 2)
    at.run()
    next(button for button in at.button if button.label.startswith("Lịch sử phiên")).click().run()
    next(button for button in at.button if button.key == "nav-workspace").click().run()

    assert at.session_state.uploaded_file_name == "study.pdf"
    assert at.session_state.uploaded_file_bytes == b"source text"
    assert at.session_state.requirements == "Focus on chapter 2."
    assert at.session_state.mcq_count == 4 and at.session_state.essay_count == 2


@pytest.mark.parametrize("filename,content,message", [
    ("notes.docx", b"unsupported", "Vui lòng chọn tệp PDF hoặc TXT."),
    ("large.txt", b"x" * (5 * 1024 * 1024 + 1), "Tệp vượt quá dung lượng tối đa 5 MB."),
])
def test_upload_rejects_invalid_file_and_size(filename, content, message):
    at = continue_to_setup(run_app())
    at.file_uploader[0].set_value((filename, content, "text/plain")).run()

    assert not at.exception
    assert at.session_state.uploaded_file_bytes is None
    assert any(message in item.value for item in at.error)


def test_user_can_clear_uploaded_file_without_losing_other_form_values():
    at = upload(run_app())
    at.text_area[0].set_value("Focus on chapter 2.").run()

    next(button for button in at.button if button.label == "Bỏ tệp").click().run()

    assert at.session_state.uploaded_file_name is None
    assert at.session_state.uploaded_file_bytes is None
    assert at.session_state.requirements == "Focus on chapter 2."


def test_mcq_hides_only_multiple_correct_answers_warning(monkeypatch):
    question = {
        **MCQ,
        "warnings": [
            "có thể có nhiều đáp án đúng",
            "A separate warning should remain visible.",
        ],
    }
    response = quiz_response(mcq=[question], essay=[])
    _calls, post = generation_post(response)
    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 1, 0)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()

    warning_text = " ".join(element.value for element in at.warning)
    assert "có thể có nhiều đáp án đúng" not in warning_text
    assert "A separate warning should remain visible." in warning_text


def _generated_mcq_app(monkeypatch, *, correct=True):
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/quiz/generate"):
            return FakeResponse(quiz_response(mcq=[dict(MCQ)], essay=[]))
        return FakeResponse(answer_response(0, correct=correct))

    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 1, 0)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()
    return at, calls


def test_correct_mcq_selection_grades_immediately_and_shows_evidence(monkeypatch):
    at, calls = _generated_mcq_app(monkeypatch)
    at.radio[0].set_value(1).run()

    assert len(calls) == 2
    assert calls[1][0].endswith("/quiz/quiz-1/answer")
    assert calls[1][1]["json"] == {"question_index": 0, "selected_answer_index": 1}
    assert any("✓ Đáp án đúng: 2004" in element.value for element in at.success)
    assert any("The observatory was founded in 2004." in element.value
               for element in at.markdown)
    assert all("điểm" not in element.label.lower() for element in at.metric)


def test_incorrect_mcq_selection_shows_incorrect_and_correct_answer(monkeypatch):
    at, _calls = _generated_mcq_app(monkeypatch, correct=False)
    at.radio[0].set_value(0).run()

    assert any("✕ Bạn đã chọn: 2001" in element.value for element in at.error)
    assert any("✓ Đáp án đúng: 2004" in element.value for element in at.success)
    assert any("The observatory was founded in 2004." in element.value
               for element in at.markdown)


def test_unchanged_mcq_selection_does_not_repeat_request(monkeypatch):
    at, calls = _generated_mcq_app(monkeypatch)
    at.radio[0].set_value(1).run()
    at.run()

    assert len(calls) == 2
    assert calls[1][0].endswith("/answer")


def test_failed_mcq_change_clears_feedback_from_previous_selection(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/quiz/generate"):
            return FakeResponse(quiz_response(mcq=[dict(MCQ)], essay=[]))
        if kwargs["json"]["selected_answer_index"] == 1:
            return FakeResponse(answer_response(0, correct=True))
        return FakeResponse({"detail": "Tạm thời không thể chấm đáp án."}, ok=False)

    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 1, 0)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()
    at.radio[0].set_value(1).run()
    assert any("✓ Đáp án đúng: 2004" in element.value for element in at.success)

    at.radio[0].set_value(0).run()

    assert len(calls) == 3
    assert at.session_state.mcq_states[0]["selected_answer_index"] == 0
    assert at.session_state.mcq_feedback == {}
    assert not any("✓ Đáp án đúng: 2004" in element.value for element in at.success)
    assert any("Tạm thời không thể chấm đáp án." in element.value for element in at.error)


def test_failed_mcq_selection_can_be_retried_without_changing_selection(monkeypatch):
    calls = []
    attempts = 0

    def post(url, **kwargs):
        nonlocal attempts
        calls.append((url, kwargs))
        if url.endswith("/quiz/generate"):
            return FakeResponse(quiz_response(mcq=[dict(MCQ)], essay=[]))
        attempts += 1
        if attempts == 1:
            return FakeResponse({"detail": "Backend grading failed."}, ok=False)
        return FakeResponse(answer_response(0, correct=False))

    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 1, 0)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()
    at.radio[0].set_value(0).run()
    assert at.session_state.mcq_states[0]["selected_answer_index"] == 0
    assert 0 in at.session_state.mcq_errors

    next(button for button in at.button if button.label == "Thử lại chấm câu này").click().run()

    assert len(calls) == 3
    assert calls[1][1]["json"] == calls[2][1]["json"] == {
        "question_index": 0, "selected_answer_index": 0}
    assert at.session_state.mcq_states[0]["selected_answer_index"] == 0
    assert 0 not in at.session_state.mcq_errors
    assert any("✕ Bạn đã chọn: 2001" in element.value for element in at.error)


def test_mcq_answer_state_updates_progress_and_survives_tab_navigation(monkeypatch):
    at, calls = _generated_essay_app(monkeypatch, responses=[
        quiz_response(), answer_response(0), GRADE,
    ])
    assert any("Đã trả lời 0/2 câu" in item.value for item in at.caption)

    at.radio[0].set_value(1).run()
    assert any("Đã trả lời 1/2 câu" in item.value for item in at.caption)
    next(tab for tab in at.tabs if tab.label.startswith("Tự luận")).run()
    assert at.session_state.mcq_states[0]["selected_answer_index"] == 1
    at = essay_box(at).set_value("A saved essay draft.").run()
    assert any("Đã trả lời 2/2 câu" in item.value for item in at.caption)
    assert len(calls) == 2


def test_history_reopens_saved_answers_without_api_calls_and_keeps_quizzes_isolated(monkeypatch):
    responses = [quiz_response(quiz_id="quiz-1", essay=[]),
                 quiz_response(quiz_id="quiz-2", essay=[])]
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/quiz/generate"):
            return FakeResponse(responses.pop(0))
        return FakeResponse(answer_response(0))

    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 1, 0)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()
    at.radio[0].set_value(1).run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()
    at.radio[0].set_value(0).run()
    calls_before_open = len(calls)

    next(button for button in at.button if button.label.startswith("Lịch sử phiên")).click().run()
    assert len(at.session_state.quiz_history) == 2
    assert any("Lịch sử phiên" in item.value for item in at.html)
    assert any("2 bài kiểm tra trong phiên này" in item.value for item in at.caption)
    assert any("notes.txt" in item.value for item in at.subheader)
    next(button for button in at.button if button.key == "history-open-quiz-1").click().run()

    assert at.session_state.page == "quiz"
    assert at.session_state.active_quiz_id == "quiz-1"
    assert at.session_state.mcq_states[0]["selected_answer_index"] == 1
    assert at.session_state.mcq_feedback[0]["response"]["is_correct"] is True
    assert len(calls) == calls_before_open
    assert at.session_state.quiz_history["quiz-2"]["mcq_states"][0][
        "selected_answer_index"] == 0


def test_history_delete_removes_only_selected_quiz(monkeypatch):
    generated = [quiz_response(quiz_id="quiz-1", essay=[]),
                 quiz_response(quiz_id="quiz-2", essay=[])]

    def post(url, **_kwargs):
        return FakeResponse(generated.pop(0))

    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 1, 0)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()
    next(button for button in at.button if button.label.startswith("Lịch sử phiên")).click().run()

    next(button for button in at.button if button.key == "history-delete-quiz-1").click().run()

    assert set(at.session_state.quiz_history) == {"quiz-2"}
    assert at.session_state.active_quiz_id == "quiz-2"


@pytest.mark.parametrize("status_code", [404, 410])
def test_expired_essay_grade_keeps_draft_and_shows_expiration_message(monkeypatch, status_code):
    def post(url, **_kwargs):
        if url.endswith("/quiz/generate"):
            return FakeResponse(quiz_response(mcq=[], essay=[dict(ESSAY)]))
        return FakeResponse({"detail": "expired"}, ok=False, status_code=status_code)

    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 0, 1)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()
    answer = "Keep this answer when the quiz expires."
    essay_box(at).set_value(answer).run()
    next(button for button in at.button if button.label == "Nộp và nhận xét").click().run()

    assert essay_box(at).value == answer
    assert at.session_state.essay_drafts["quiz-1:essay-1"] == answer
    assert "quiz-1:essay-1" not in at.session_state.essay_results
    assert any("Bài kiểm tra đã hết hạn" in item.value for item in at.error)


def test_no_numeric_mcq_score_is_rendered(monkeypatch):
    at, _calls = _generated_mcq_app(monkeypatch)
    at.radio[0].set_value(1).run()

    assert not at.metric
    assert all("score" not in str(element.value).lower() for element in at.markdown)
    assert all("percentage" not in str(element.value).lower() for element in at.markdown)


def _generated_essay_app(monkeypatch, responses=None):
    calls = []
    responses = responses or [quiz_response(mcq=[], essay=[dict(ESSAY)]), GRADE]

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse(responses.pop(0))

    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 0, 1)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()
    return at, calls


def test_essay_grading_uses_correct_quiz_and_question_ids(monkeypatch):
    at, calls = _generated_essay_app(monkeypatch)
    essay_box(at).set_value("The observatory supports research.").run()
    next(button for button in at.button if button.label == "Nộp và nhận xét").click().run()

    assert len(calls) == 2
    assert calls[1][0].endswith("/quiz/quiz-1/essay/essay-1/grade")
    assert calls[1][1]["json"] == {"answer": "The observatory supports research."}
    at.run()
    assert len(calls) == 2


def test_essay_feedback_is_qualitative_and_shows_verified_location(monkeypatch):
    at, _calls = _generated_essay_app(monkeypatch)
    essay_box(at).set_value("The observatory supports research.").run()
    next(button for button in at.button if button.label == "Nộp và nhận xét").click().run()

    assert any("Đúng một phần" in element.value for element in at.warning)
    assert any("Ý trả lời đúng" in element.value for element in at.markdown)
    assert any("Đáp án tham khảo" in element.value for element in at.markdown)
    assert any("Dòng TXT 1–2" in element.value for element in at.caption)
    assert not at.metric


def test_essay_reference_answer_is_hidden_until_grading(monkeypatch):
    at, calls = _generated_essay_app(monkeypatch)

    assert len(calls) == 1
    assert all("It supports research and education." not in str(element.value)
               for element in at.markdown)


def test_history_reopens_essay_draft_feedback_and_evidence_without_regrading(monkeypatch):
    at, calls = _generated_essay_app(monkeypatch)
    answer = "The observatory supports research."
    essay_box(at).set_value(answer).run()
    next(button for button in at.button if button.label == "Nộp và nhận xét").click().run()
    call_count = len(calls)

    next(button for button in at.button if button.label.startswith("Lịch sử phiên")).click().run()
    next(button for button in at.button if button.key == "history-open-quiz-1").click().run()

    assert essay_box(at).value == answer
    assert at.session_state.essay_results["quiz-1:essay-1"]["response"] == GRADE
    assert any("Bằng chứng nguồn đã xác minh" in item.value for item in at.markdown)
    at.run()
    assert len(calls) == call_count


@pytest.mark.parametrize("line_end", [None, "2", 0])
def test_txt_evidence_with_invalid_line_end_is_safe_and_keeps_valid_fields(monkeypatch, line_end):
    evidence_result = {
        **GRADE,
        "evidence": [{
            "source_id": "txt-par0001",
            "source_filename": "notes.txt",
            "page_number": 3,
            "paragraph_number": 4,
            "line_start": 1,
            "line_end": line_end,
            "quote": "Verified quote remains visible.",
        }],
    }
    at, _calls = _generated_essay_app(
        monkeypatch, responses=[quiz_response(mcq=[], essay=[dict(ESSAY)]), evidence_result])
    essay_box(at).set_value("Answer for evidence test.").run()
    next(button for button in at.button if button.label == "Nộp và nhận xét").click().run()

    assert not at.exception
    assert any("Nguồn: notes.txt" in element.value for element in at.caption)
    assert any("Trang PDF 3" in element.value and "Đoạn 4" in element.value
               for element in at.caption)
    assert all("Dòng TXT" not in element.value for element in at.caption)
    assert any("Verified quote remains visible." in element.value for element in at.markdown)


def test_essay_draft_persists_across_reruns(monkeypatch):
    at, calls = _generated_essay_app(monkeypatch)
    essay_box(at).set_value("A saved draft.").run()
    at.run()

    assert essay_box(at).value == "A saved draft."
    assert at.session_state.essay_drafts["quiz-1:essay-1"] == "A saved draft."
    assert len(calls) == 1


def test_changing_essay_answer_invalidates_old_grade(monkeypatch):
    at, _calls = _generated_essay_app(monkeypatch)
    essay_box(at).set_value("First answer.").run()
    next(button for button in at.button if button.label == "Nộp và nhận xét").click().run()
    assert "quiz-1:essay-1" in at.session_state.essay_results

    essay_box(at).set_value("Changed answer.").run()

    assert "quiz-1:essay-1" not in at.session_state.essay_results
    assert essay_box(at).value == "Changed answer."


def test_new_quiz_clears_mcq_essay_drafts_and_results(monkeypatch):
    generated = [quiz_response(), quiz_response(quiz_id="quiz-2")]
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/quiz/generate"):
            return FakeResponse(generated.pop(0))
        if url.endswith("/answer"):
            return FakeResponse(answer_response(0))
        return FakeResponse(GRADE)

    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 1, 1)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()
    at.radio[0].set_value(1).run()
    essay_box(at).set_value("An old draft.").run()
    next(button for button in at.button if button.label == "Nộp và nhận xét").click().run()
    assert at.session_state.mcq_feedback and at.session_state.essay_results

    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()

    assert at.session_state.quiz["id"] == "quiz-2"
    assert at.session_state.mcq_feedback == {}
    assert at.session_state.essay_drafts == {}
    assert at.session_state.essay_results == {}
    assert at.session_state.mcq_states[0] == {
        "selected_answer_index": None, "is_correct": None}


def test_backend_connection_error_is_displayed(monkeypatch):
    def failed_post(*_args, **_kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "post", failed_post)
    at = upload(run_app())
    configure_counts(at, 1, 0)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()

    assert any("Không kết nối được backend" in element.value for element in at.error)
    assert at.session_state.page == "setup"


def test_generation_http_502_shows_backend_detail_without_rerun(monkeypatch):
    detail = "synthetic 502 detail"
    calls = []
    reruns = []

    def failed_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse({"detail": detail}, ok=False, status_code=502)

    monkeypatch.setattr(requests, "post", failed_post)
    monkeypatch.setattr(st, "rerun", lambda: reruns.append(True))
    at = upload(run_app())
    configure_counts(at, 3, 1)
    at.run()
    at.button(key="generate_quiz").click().run()

    assert len(calls) == 1
    assert calls[0][0].endswith("/quiz/generate")
    assert calls[0][1]["timeout"] == 600
    assert at.session_state.page == "setup"
    assert any(element.value == detail for element in at.error)
    assert reruns == []
    assert not at.exception


def test_generation_http_502_with_non_json_body_uses_fallback(monkeypatch):
    monkeypatch.setattr(
        requests, "post",
        lambda *_args, **_kwargs: FakeResponse(
            None, ok=False, valid_json=False, status_code=502))
    at = upload(run_app())
    configure_counts(at, 3, 1)
    at.run()
    at.button(key="generate_quiz").click().run()

    assert not at.exception
    assert at.session_state.page == "setup"
    assert any("Backend" in element.value for element in at.error)


def test_generation_timeout_is_displayed_and_keeps_setup_page(monkeypatch):
    calls = []

    def timed_out(url, **kwargs):
        calls.append((url, kwargs))
        raise requests.Timeout("synthetic timeout")

    monkeypatch.setattr(requests, "post", timed_out)
    at = upload(run_app())
    configure_counts(at, 3, 1)
    at.run()
    at.button(key="generate_quiz").click().run()

    assert len(calls) == 1
    assert at.session_state.page == "setup"
    assert any("backend" in element.value for element in at.error)
    assert not at.exception


def test_generation_request_can_be_retried_after_failure(monkeypatch):
    calls = []
    responses = [
        FakeResponse({"detail": "synthetic failure"}, ok=False, status_code=502),
        FakeResponse(quiz_response(quiz_id="quiz-retry")),
    ]

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return responses.pop(0)

    monkeypatch.setattr(requests, "post", post)
    at = upload(run_app())
    configure_counts(at, 3, 1)
    at.run()
    at.button(key="generate_quiz").click().run()

    assert len(calls) == 1
    assert at.session_state.page == "setup"
    assert any(element.value == "synthetic failure" for element in at.error)

    at.button(key="generate_quiz").click().run()

    assert len(calls) == 2
    assert all(call[0].endswith("/quiz/generate") for call in calls)
    assert at.session_state.page == "quiz"
    assert at.session_state.quiz["id"] == "quiz-retry"
    assert not at.exception


def test_generation_spinner_context_exits_after_http_error(monkeypatch):
    spinner_events = []

    class TrackedSpinner:
        def __enter__(self):
            spinner_events.append("enter")

        def __exit__(self, *_args):
            spinner_events.append("exit")

    monkeypatch.setattr(st, "spinner", lambda *_args, **_kwargs: TrackedSpinner())
    monkeypatch.setattr(
        requests, "post",
        lambda *_args, **_kwargs: FakeResponse(
            {"detail": "synthetic failure"}, ok=False, status_code=502))
    at = upload(run_app())
    configure_counts(at, 3, 1)
    at.run()
    at.button(key="generate_quiz").click().run()

    assert spinner_events == ["enter", "exit"]
    assert at.session_state.page == "setup"
    assert not at.exception


def test_backend_validation_detail_is_displayed(monkeypatch):
    def failed_post(*_args, **_kwargs):
        return FakeResponse({"detail": "Tài liệu quá ngắn."}, ok=False)

    monkeypatch.setattr(requests, "post", failed_post)
    at = upload(run_app())
    configure_counts(at, 1, 0)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()

    assert any("Tài liệu quá ngắn." in element.value for element in at.error)


def test_invalid_json_response_is_displayed(monkeypatch):
    monkeypatch.setattr(
        requests, "post", lambda *_args, **_kwargs: FakeResponse(None, valid_json=False))
    at = upload(run_app())
    configure_counts(at, 1, 0)
    at.run()
    next(button for button in at.button if button.label == "Tạo bài kiểm tra").click().run()

    assert any("Backend trả về dữ liệu không hợp lệ." in element.value for element in at.error)


def test_both_question_counts_cannot_be_zero_and_no_difficulty_selector():
    at = continue_to_setup(run_app())
    configure_counts(at, 0, 0)
    at.run()

    assert any(button.label == "Tạo bài kiểm tra" and button.disabled for button in at.button)
    assert any("Chọn ít nhất một câu" in element.value for element in at.info)
    assert not at.selectbox


@pytest.mark.parametrize("start,key,expected_page", [
    ("history", "nav-intro", "intro"),
    ("intro", "nav-workspace", "setup"),
    ("intro", "nav-history", "history"),
])
def test_each_nav_button_switches_page_in_one_click_and_is_highlighted(start, key, expected_page):
    at = AppTest.from_file(str(APP_PATH))
    at.session_state["page"] = start
    at.run()

    at.button(key=key).click().run()

    assert not at.exception
    assert at.session_state.page == expected_page
    for nav_key in ("nav-intro", "nav-workspace", "nav-history"):
        expected_type = "primary" if nav_key == key else "secondary"
        assert at.button(key=nav_key).proto.type == expected_type


def test_transparent_streamlit_header_does_not_capture_nav_clicks():
    source = APP_PATH.read_text(encoding="utf-8")

    assert ('[data-testid="stHeader"], [data-testid="stHeader"] * '
            '{pointer-events:none;}') in source
    assert ('[data-testid="stHeader"] button, [data-testid="stHeader"] a '
            '{pointer-events:auto;}') in source
