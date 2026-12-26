import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402
from app.generator import GenerationError  # noqa: E402

app = main.app

TEXT = ("Trường được thành lập vào năm 2006. Khoa mới mở vào năm 2010. "
        "Thư viện hoạt động từ năm 2012. Xưởng được xây vào năm 2015.")


def test_create_and_grade():
    client = TestClient(app)
    quiz = client.post("/quiz", files={"file": ("a.txt", TEXT.encode())}).json()
    assert quiz["questions"] and "correct" not in quiz["questions"][0]
    result = client.post(f"/quiz/{quiz['id']}/grade",
                         json={"answers": [None] * len(quiz["questions"])}).json()
    assert result["score"] == 0 and result["results"][0]["evidence"]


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
