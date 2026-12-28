import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import essay, main  # noqa: E402
from app.gemini_client import GeminiError  # noqa: E402
from app.pipeline import RequirementNotFoundError  # noqa: E402
from app.pipeline import MCQQuizResult  # noqa: E402


TEXT = "This source explains the solar system. Earth orbits the Sun once every year. " * 3
MCQ = {"question": "What does Earth orbit?", "options": ["Moon", "Sun", "Mars", "Venus"],
       "correct": 1, "evidence": "Earth orbits the Sun once every year.", "warnings": []}
ESSAY = {"question": "Explain Earth's orbit.", "reference_answer": "Earth orbits the Sun.",
         "key_points": ["Earth orbits the Sun."],
         "evidence": [{"source_id": "txt-par0001", "source_filename": "a.txt",
                       "paragraph_number": 1, "line_start": 1, "line_end": 1,
                       "quote": "Earth orbits the Sun once every year."}]}


def setup(monkeypatch, mcq=None, essay_result=None):
    monkeypatch.setattr(main, "extract_document_with_sources", lambda *_: {
        "text": TEXT, "sources": [{"source_id": "txt-par0001", "source_text": TEXT,
                                    "source_filename": "a.txt", "paragraph_number": 1,
                                    "line_start": 1, "line_end": 1}]})
    monkeypatch.setattr(main, "build_quiz", Mock(return_value=mcq or [MCQ]))
    monkeypatch.setattr(main, "generate_essay", Mock(return_value={"questions": essay_result or [ESSAY]}))
    main.quizzes.clear()


def generate(client, mcq=0, essays=0, filename="a.txt", data=b"source"):
    return client.post("/quiz/generate", data={"mcq_count": mcq, "essay_count": essays},
                       files={"file": (filename, data)})


@pytest.mark.parametrize("mcq,essays,expected", [(1, 0, (1, 0)), (0, 1, (0, 1)), (1, 1, (1, 1))])
def test_unified_generation_modes_and_no_answer_leakage(monkeypatch, mcq, essays, expected):
    setup(monkeypatch)
    response = generate(TestClient(main.app), mcq, essays)
    assert response.status_code == 200
    body = response.json()
    assert body["counts"] == {"mcq": expected[0], "essay": expected[1]}
    assert body["mode"] in {"demo", "model"}
    assert all("correct" not in item for item in body["mcq_questions"])
    assert all("reference_answer" not in item and "key_points" not in item and "evidence" not in item
               for item in body["essay_questions"])
    assert "score" not in body and "total" not in body


def test_timeout_returns_partial_mcq_and_continues_essay_generation(monkeypatch):
    setup(monkeypatch, essay_result=[ESSAY])
    monkeypatch.setattr(main, "build_quiz", Mock(return_value=MCQQuizResult(
        [MCQ], requested=2, timed_out=True)))

    response = generate(TestClient(main.app), mcq=2, essays=1)

    assert response.status_code == 200
    body = response.json()
    assert body["mcq_generation"] == {
        "requested": 2, "generated": 1, "missing": 1, "timed_out": True,
    }
    assert body["counts"] == {"mcq": 1, "essay": 1}
    assert body["essay_questions"][0]["question"] == ESSAY["question"]
    main.generate_essay.assert_called_once()


@pytest.mark.parametrize("values", [(0, 0), (-1, 1), (21, 0), (0, 11)])
def test_unified_generation_rejects_invalid_counts(monkeypatch, values):
    setup(monkeypatch)
    assert generate(TestClient(main.app), *values).status_code == 422


def test_unified_generation_rejects_bad_file_and_oversized_file():
    client = TestClient(main.app)
    assert generate(client, 1, filename="a.docx").status_code == 400
    assert generate(client, 1, filename="a.txt", data=b"x" * (main.MAX_BYTES + 1)).status_code == 413


def test_unified_generation_rejects_unreadable_and_short_documents(monkeypatch):
    client = TestClient(main.app)
    monkeypatch.setattr(main, "extract_document_with_sources", Mock(side_effect=RuntimeError("secret")))
    assert generate(client, 1).status_code == 400
    monkeypatch.setattr(main, "extract_document_with_sources", lambda *_: {"text": "tiny", "sources": []})
    assert generate(client, 1).status_code == 422


def test_answers_validate_indexes_and_do_not_mutate_sibling_questions(monkeypatch):
    setup(monkeypatch, mcq=[MCQ, {**MCQ, "correct": 2}])
    client = TestClient(main.app)
    body = generate(client, 2).json()
    quiz_id = body["id"]
    base = f"/quiz/{quiz_id}/answer"
    assert client.post(base, json={"question_index": 2, "selected_answer_index": 0}).status_code == 422
    assert client.post(base, json={"question_index": 0, "selected_answer_index": 4}).status_code == 422
    wrong = client.post(base, json={"question_index": 0, "selected_answer_index": 0}).json()
    right = client.post(base, json={"question_index": 1, "selected_answer_index": 2}).json()
    assert wrong["is_correct"] is False and wrong["correct_answer_index"] == 1
    assert wrong["correct_answer"] == "Sun"
    assert right["is_correct"] is True and right["correct_answer_index"] == 2
    assert "source_evidence" in right and "score" not in right and "total" not in right
    assert right["explanation"] is None
    assert right["source_evidence"] == MCQ["evidence"]


def test_answer_invalid_and_expired_quiz_ids(monkeypatch):
    setup(monkeypatch)
    client = TestClient(main.app)
    assert client.post("/quiz/missing/answer", json={"question_index": 0,
                      "selected_answer_index": 0}).status_code == 404
    main.quizzes["expired"] = (time.time() - main.TTL - 1,
                                {"mcq": [MCQ], "mcq_answers": [{"selected_answer_index": None,
                                                                 "is_correct": None}], "essay": []})
    assert client.post("/quiz/expired/answer", json={"question_index": 0,
                      "selected_answer_index": 0}).status_code == 410


def test_requirements_are_forwarded_to_essay_generation(monkeypatch):
    setup(monkeypatch)
    client = TestClient(main.app)
    response = client.post("/quiz/generate", data={"mcq_count": 1, "essay_count": 1,
                              "requirements": "Focus on cause and effect."},
                           files={"file": ("a.txt", b"source")})
    assert response.status_code == 200
    kwargs = main.generate_essay.call_args.kwargs
    assert kwargs["requirements"] == "Focus on cause and effect."
    assert "difficulty" not in kwargs
    assert main.build_quiz.call_args.kwargs["requirements"] == "Focus on cause and effect."


def test_retrieval_returns_isolated_answers_without_unanswered_answer_keys(monkeypatch):
    setup(monkeypatch, mcq=[MCQ, {**MCQ, "correct": 2}])
    client = TestClient(main.app)
    quiz_id = generate(client, 2).json()["id"]
    first = client.get(f"/quiz/{quiz_id}").json()["mcq_questions"]
    assert first[0]["selected_answer_index"] is None and first[0]["is_correct"] is None
    assert first[1]["selected_answer_index"] is None and first[1]["is_correct"] is None
    assert all("correct" not in question for question in first)
    client.post(f"/quiz/{quiz_id}/answer",
                json={"question_index": 0, "selected_answer_index": 1})
    restored = client.get(f"/quiz/{quiz_id}").json()["mcq_questions"]
    assert restored[0]["selected_answer_index"] == 1 and restored[0]["is_correct"] is True
    assert restored[1]["selected_answer_index"] is None and restored[1]["is_correct"] is None
    assert all("correct" not in question for question in restored)


def test_unified_generation_sanitizes_gemini_failures(monkeypatch):
    setup(monkeypatch)
    monkeypatch.setattr(main, "generate_essay", Mock(side_effect=GeminiError("SECRET provider path")))
    response = generate(TestClient(main.app), 0, 1)
    assert response.status_code == 502
    assert "SECRET" not in response.text and "Traceback" not in response.text


def test_unified_generation_reports_unmatched_mcq_requirements(monkeypatch):
    setup(monkeypatch)
    monkeypatch.setattr(main, "build_quiz", Mock(side_effect=RequirementNotFoundError(
        "Không tìm thấy chủ đề hoặc nội dung trong yêu cầu ở tài liệu đã tải lên.")))
    response = TestClient(main.app).post(
        "/quiz/generate", data={"mcq_count": 1, "essay_count": 0,
                                "requirements": "Tập trung núi lửa dưới biển"},
        files={"file": ("a.txt", b"uploaded")})
    assert response.status_code == 422
    assert "Không tìm thấy" in response.json()["detail"]


def test_essay_requirements_are_prompt_data_and_evidence_stays_verified():
    sdk = Mock()
    sdk.generate_json.side_effect = [
        {"bundles": [{"evidence": [{
            "source_id": "s1", "quote": "Alpha signal was 42 units.",
        }]}]},
        {"questions": [{
            "evidence_bundle_index": 0,
            "question": "What is the stated value?",
            "reference_answer": "Alpha signal was 42 units.",
            "key_points": ["Alpha signal 42 units"],
        }]},
    ]
    result = essay.generate_essay("The study reports a measured result. Alpha signal was 42 units.", 1, client=sdk,
                                  sources=[{"source_id": "s1", "source_text": "Alpha signal was 42 units."}],
                                  requirements="Ask about the signal value.")
    assert result["questions"][0]["evidence"][0]["quote"] == "Alpha signal was 42 units."
    assert result["questions"][0]["evidence"][0]["source_id"] == "s1"
    assert sdk.generate_json.call_count == 2
    assert all("Ask about the signal value." in call.args[0]
               for call in sdk.generate_json.call_args_list)


@pytest.mark.parametrize("field,value", [
    ("question_index", True), ("selected_answer_index", False),
    ("question_index", -1), ("selected_answer_index", -1),
    ("question_index", 0.0), ("selected_answer_index", 1.0),
    ("question_index", "0"), ("selected_answer_index", "1"),
])
def test_answer_rejects_non_strict_or_negative_indexes(monkeypatch, field, value):
    setup(monkeypatch)
    client = TestClient(main.app)
    quiz_id = generate(client, 1).json()["id"]
    payload = {"question_index": 0, "selected_answer_index": 1}
    payload[field] = value
    assert client.post(f"/quiz/{quiz_id}/answer", json=payload).status_code == 422


def test_answer_state_isolated_and_reanswer_recomputes_correctness(monkeypatch):
    setup(monkeypatch, mcq=[MCQ, {**MCQ, "correct": 2}])
    client = TestClient(main.app)
    quiz_id = generate(client, 2).json()["id"]
    endpoint = f"/quiz/{quiz_id}/answer"
    client.post(endpoint, json={"question_index": 0, "selected_answer_index": 0})
    before = main.quizzes[quiz_id][1]["mcq_answers"].copy()
    client.post(endpoint, json={"question_index": 0, "selected_answer_index": 1})
    after = main.quizzes[quiz_id][1]["mcq_answers"]
    assert before[1] == after[1] == {"selected_answer_index": None, "is_correct": None}
    assert after[0] == {"selected_answer_index": 1, "is_correct": True}
    response = client.post(endpoint, json={"question_index": 0, "selected_answer_index": 0}).json()
    assert response["is_correct"] is False
    assert main.quizzes[quiz_id][1]["mcq_answers"][0] == {"selected_answer_index": 0, "is_correct": False}


def test_unified_retrieval_never_exposes_essay_answers(monkeypatch):
    setup(monkeypatch)
    client = TestClient(main.app)
    created = generate(client, 0, 1).json()
    fetched = client.get(f"/quiz/{created['id']}").json()
    for payload in (created, fetched):
        encoded = str(payload)
        assert "reference_answer" not in encoded
        assert "key_points" not in encoded
        assert "evidence" not in encoded
    assert "question_id" in fetched["essay_questions"][0]


def test_unified_essay_grading_uses_backend_owned_data(monkeypatch):
    setup(monkeypatch)
    received = {}
    sdk = Mock()
    sdk.generate_json.return_value = {
        "status": "partially_correct", "correct_content": [], "missing_or_incorrect": [],
        "reference_answer": ESSAY["reference_answer"], "feedback": "Add more detail.",
        "suggestions": [], "evidence": [{"source_id": "txt-par0001",
                                            "quote": "Earth orbits the Sun once every year."}],
    }

    def fake_grade(question, answer, reference, key_points, document, **kwargs):
        received.update(question=question, answer=answer, reference=reference,
                        key_points=key_points, document=document, kwargs=kwargs)
        return essay.grade_essay(question, answer, reference, key_points, document,
                                 client=sdk, **kwargs)

    monkeypatch.setattr(main, "grade_essay", fake_grade)
    client = TestClient(main.app)
    created = generate(client, 0, 1).json()
    question_id = created["essay_questions"][0]["question_id"]
    response = client.post(f"/quiz/{created['id']}/essay/{question_id}/grade", json={
        "answer": "Earth orbits the Sun.", "reference_answer": "CLIENT OVERRIDE",
        "key_points": ["CLIENT OVERRIDE"],
    })
    assert response.status_code == 200
    assert response.json()["evidence"][0]["quote"] == "Earth orbits the Sun once every year."
    assert response.json()["evidence"][0]["source_filename"] == "a.txt"
    assert received["question"] == ESSAY["question"]
    assert received["answer"] == "Earth orbits the Sun."
    assert received["reference"] == ESSAY["reference_answer"]
    assert received["key_points"] == ESSAY["key_points"]
    assert received["document"] == TEXT
    assert received["kwargs"]["sources"] == main.quizzes[created["id"]][1]["sources"]
    assert received["kwargs"]["source_filename"] == "a.txt"


def test_unified_essay_grading_sanitizes_gemini_failures(monkeypatch):
    setup(monkeypatch)
    monkeypatch.setattr(main, "grade_essay", Mock(side_effect=GeminiError("SECRET detail")))
    client = TestClient(main.app)
    created = generate(client, 0, 1).json()
    question_id = created["essay_questions"][0]["question_id"]
    response = client.post(f"/quiz/{created['id']}/essay/{question_id}/grade", json={"answer": "response"})
    assert response.status_code == 502
    assert "SECRET" not in response.text and "Traceback" not in response.text


def test_legacy_grade_rejects_unified_state_without_type_error(monkeypatch):
    setup(monkeypatch)
    client = TestClient(main.app)
    quiz_id = generate(client, 1, 1).json()["id"]
    response = client.post(f"/quiz/{quiz_id}/grade", json={"answers": [1]})
    assert response.status_code == 422
    assert "Traceback" not in response.text
