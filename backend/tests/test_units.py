import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "backend"), str(root / "training")]
from app import answers, distractors, document, main  # noqa: E402
from app.validator import validate  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from human_eval import summarize  # noqa: E402


def test_chunk_overlaps_one_sentence():
    parts = document.chunk("Câu một. Câu hai. Câu ba.", size=18)
    assert parts == ["Câu một. Câu hai.", "Câu hai. Câu ba."]


def test_extracts_year():
    assert ("2006", "year") in answers.extract("Trường mở năm 2006.")


def test_no_invented_distractors():
    assert distractors.make("2006", "year", [("2007", "year")]) is None


def test_validator_statuses():
    ev = "Trường mở năm 2006, khoa mở năm 2007."
    item = {"question": "Trường mở vào năm nào?", "correct": 0, "evidence": ev,
            "options": ["2006", "2008", "2009", "2010"]}
    assert validate(item, ev, [], "model")[0] == "PASS"
    conflicting_context = "Trường mở vào năm 2006. Trường mở vào năm 2007."
    ambiguous_item = {**item, "evidence": "Trường mở vào năm 2006.",
                      "options": ["2006", "2007", "2009", "2010"]}
    assert validate(ambiguous_item, conflicting_context, [], "model")[0] == "WARNING"
    assert validate({**item, "question": ""}, ev, [], "model")[0] == "FAIL"


def test_api_errors():
    client = TestClient(main.app)
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/quiz/khong-co").status_code == 404
    main.quizzes["cu"] = (0, [])
    assert client.get("/quiz/cu").status_code == 410
    assert client.post("/quiz", files={"file": ("a.txt", b"ngan")}).status_code == 422


def test_human_summary():
    rows = [{"id": "1", "correctness": "3", "relevance": "", "clarity": "",
             "answerability": "", "distractor_quality": ""}]
    assert summarize(rows, rows)["correctness"]["mean"] == 3


def test_lowercase_accented_word_is_not_a_name():
    found = [a for a, _ in answers.extract("Nó được Đại học Stanford nghiên cứu.")]
    assert not any(a.startswith("được") for a in found)
    assert any("Stanford" in a for a in found)
