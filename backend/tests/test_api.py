import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402
from app.generator import GenerationError  # noqa: E402
from app.mcq_gemini import (  # noqa: E402
    MCQGeminiConfigurationError,
    MCQGeminiRequestError,
    MCQGeminiResponseError,
)

app = main.app

TEXT = ("Trường được thành lập vào năm 2006. Khoa mới mở vào năm 2010. "
        "Thư viện hoạt động từ năm 2012. Xưởng được xây vào năm 2015.")
MCQ = {
    "question": "Trường được thành lập vào năm nào?",
    "options": ["2006", "2007", "2008", "2009"],
    "correct": 0,
    "evidence": "Trường được thành lập vào năm 2006.",
    "status": "PASS",
    "warnings": [],
}


@pytest.fixture(autouse=True)
def _fake_mcq_pipeline(monkeypatch):
    monkeypatch.setattr(main, "build_quiz", lambda *_args, **_kwargs: [dict(MCQ)])


def test_create_and_grade():
    client = TestClient(app)
    quiz = client.post("/quiz", files={"file": ("a.txt", TEXT.encode())}).json()
    assert quiz["questions"] and "correct" not in quiz["questions"][0]
    result = client.post(f"/quiz/{quiz['id']}/grade",
                         json={"answers": [None] * len(quiz["questions"])}).json()
    assert result["score"] == 0 and result["results"][0]["evidence"]
    assert result["results"][0]["explanation"] is None


def test_quiz_success_response_contract_is_unchanged():
    response = TestClient(app).post("/quiz", files={"file": ("a.txt", TEXT.encode())})
    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"id", "mode", "questions"}
    assert payload["questions"]
    assert set(payload["questions"][0]) == {"question", "options", "warnings"}
    assert "correct" not in payload["questions"][0]


def test_rejects_other_files():
    r = TestClient(app).post("/quiz", files={"file": ("a.doc", b"x")})
    assert r.status_code == 400


def test_quiz_parser_exception_does_not_expose_internal_details(monkeypatch):
    monkeypatch.setattr(main, "extract_text", lambda *_args: (_ for _ in ()).throw(
        RuntimeError("SECRET C:\\private\\parser.py stack trace")))
    response = TestClient(app).post("/quiz", files={"file": ("a.txt", TEXT.encode())})
    assert response.status_code == 400
    assert response.json()["detail"] == "Không thể đọc tài liệu. Hãy kiểm tra file PDF hoặc TXT."
    assert "SECRET" not in response.text
    assert "parser.py" not in response.text
    assert "Traceback" not in response.text


def test_quiz_generation_error_does_not_expose_model_details(monkeypatch):
    monkeypatch.setattr(main, "build_quiz", lambda *_args: (_ for _ in ()).throw(
        GenerationError("SECRET model weights at C:\\models\\checkpoint; stack trace")))
    response = TestClient(app).post("/quiz", files={"file": ("a.txt", TEXT.encode())})
    assert response.status_code == 500
    assert response.json()["detail"] == "Không thể sinh câu hỏi từ tài liệu. Vui lòng thử lại."
    assert "SECRET" not in response.text
    assert "checkpoint" not in response.text
    assert "Traceback" not in response.text


def test_quiz_unexpected_pipeline_exception_does_not_expose_internal_details(monkeypatch):
    monkeypatch.setattr(main, "build_quiz", lambda *_args: (_ for _ in ()).throw(
        RuntimeError("SECRET provider config C:\\private\\model; stack trace")))
    response = TestClient(app).post("/quiz", files={"file": ("a.txt", TEXT.encode())})
    assert response.status_code == 500
    assert response.json()["detail"] == "Đã xảy ra lỗi khi tạo quiz. Vui lòng thử lại."
    assert "SECRET" not in response.text
    assert "private" not in response.text
    assert "Traceback" not in response.text


def _post_mcq_route(client, route):
    files = {"file": ("a.txt", (TEXT * 2).encode())}
    if route == "/quiz":
        return client.post(route, files=files)
    return client.post(route, files=files, data={"mcq_count": 1, "essay_count": 0})


@pytest.mark.parametrize("route", ["/quiz", "/quiz/generate"])
@pytest.mark.parametrize(("error_type", "expected_status"), [
    (MCQGeminiConfigurationError, 503),
    (MCQGeminiResponseError, 502),
    (MCQGeminiRequestError, 502),
])
def test_mcq_service_errors_map_to_safe_http_responses(monkeypatch, route,
                                                       error_type, expected_status):
    monkeypatch.setattr(main, "build_quiz", lambda *_args, **_kwargs: (_ for _ in ()).throw(
        error_type("SECRET provider response, API_KEY=do-not-show")))

    response = _post_mcq_route(TestClient(app), route)

    assert response.status_code == expected_status
    assert "SECRET" not in response.text
    assert "API_KEY" not in response.text
    assert "provider response" not in response.text
    assert "Traceback" not in response.text


def test_mcq_response_error_logs_safe_diagnostics_and_keeps_502(monkeypatch, caplog):
    error = MCQGeminiResponseError(
        "PRIVATE_PROMPT PRIVATE_EVIDENCE PRIVATE_ANSWER PRIVATE_DISTRACTOR API_KEY=secret",
        category="distractor_invalid", stage="response_validation", origin="local_validation",
        batch_size=3, candidate_count=3, candidate_index=1, candidate_id="mcq-000001")
    monkeypatch.setattr(main, "build_quiz", lambda *_args, **_kwargs: (_ for _ in ()).throw(error))

    with caplog.at_level("WARNING", logger=main.__name__):
        response = _post_mcq_route(TestClient(app), "/quiz")

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Dịch vụ tạo câu hỏi trắc nghiệm trả về phản hồi không hợp lệ.")
    assert "category=distractor_invalid" in caplog.text
    assert "stage=response_validation" in caplog.text
    assert "origin=local_validation" in caplog.text
    assert "batch_size=3" in caplog.text
    assert "candidate_index=1" in caplog.text
    assert "mcq-000001" in caplog.text
    assert all(secret not in caplog.text for secret in (
        "PRIVATE_PROMPT", "PRIVATE_EVIDENCE", "PRIVATE_ANSWER",
        "PRIVATE_DISTRACTOR", "API_KEY", "secret"))


@pytest.mark.parametrize("route", ["/quiz", "/quiz/generate"])
@pytest.mark.parametrize("failure", ["provider authentication", "provider timeout"])
def test_unclassified_provider_failures_use_safe_upstream_response(monkeypatch, route, failure):
    monkeypatch.setattr(main, "build_quiz", lambda *_args, **_kwargs: (_ for _ in ()).throw(
        MCQGeminiRequestError(f"SECRET {failure}; API_KEY=do-not-show")))

    response = _post_mcq_route(TestClient(app), route)

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Không thể tạo câu hỏi trắc nghiệm do dịch vụ xử lý đang gặp sự cố.")
    assert "SECRET" not in response.text
    assert "API_KEY" not in response.text
    assert failure not in response.text


@pytest.mark.parametrize("route", ["/quiz", "/quiz/generate"])
def test_no_valid_mcq_candidates_returns_explicit_422(monkeypatch, route):
    monkeypatch.setattr(main, "build_quiz", lambda *_args, **_kwargs: [])

    response = _post_mcq_route(TestClient(app), route)

    assert response.status_code == 422
    assert response.json()["detail"] == "Không tạo được câu hỏi trắc nghiệm hợp lệ từ tài liệu."


def test_unified_quiz_success_response_schema_is_unchanged():
    response = _post_mcq_route(TestClient(app), "/quiz/generate")

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {
        "id", "mode", "mcq_questions", "essay_questions", "counts", "mcq_generation",
    }
    assert set(payload["mcq_questions"][0]) == {
        "question", "options", "warnings", "selected_answer_index", "is_correct",
    }
    assert payload["counts"] == {"mcq": 1, "essay": 0}
    assert payload["mcq_generation"] == {
        "requested": 1, "generated": 1, "missing": 0, "timed_out": False,
    }
