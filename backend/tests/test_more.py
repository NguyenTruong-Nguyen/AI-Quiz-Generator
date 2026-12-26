import sys
from pathlib import Path

import pytest

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "backend"), str(root / "training")]
from app import answers, main  # noqa: E402
from app.generator import Generator  # noqa: E402
from app.validator import validate  # noqa: E402
from checks import check_rows  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from human_eval import CRITERIA, kappa, summarize  # noqa: E402
from metrics import compute, prepare  # noqa: E402


@pytest.mark.parametrize("sentence, expected", [
    ("Nhóm ở Đại học Stanford nghiên cứu.", "Đại học Stanford"),
    ("Ông học ở Stanford.", "Stanford"),
    ("Tác giả là Nguyễn Du.", "Nguyễn Du"),
    ("Trụ sở đặt tại Đà Nẵng.", "Đà Nẵng"),
    ("Ông làm việc cho Viện Pasteur.", "Viện Pasteur"),
])
def test_names_without_underthesea(monkeypatch, sentence, expected):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    assert (expected, "name") in answers.extract(sentence)


def test_sentence_start_and_compounds_are_not_names(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    assert answers.extract("Sinh viên học môn Công nghệ.") == []


EV = "Hai thành phố lớn là Huế và Vinh."
ITEM = {"question": "Thành phố lớn là gì?", "options": ["Huế", "A1", "B2", "C3"],
        "correct": 0, "evidence": EV}


@pytest.mark.parametrize("change", [
    {"correct": 4}, {"correct": -1}, {"correct": None}, {"options": []},
    {"options": None}, {"question": " "}, {"evidence": "khác"}, {"evidence": None},
    {"options": ["Huế", "huế", "B2", "C3"]}, {"options": ["Đà Lạt", "A1", "B2", "C3"]},
    {"options": ["Huế", "Vinh", "B2", "C3"]},
])
def test_validator_fails(change):
    assert validate({**ITEM, **change}, EV, [], "model")[0] == "FAIL"


def test_missing_model_never_falls_back_to_demo(tmp_path):
    with pytest.raises(RuntimeError):
        Generator(str(tmp_path))


def test_metric_inputs_and_errors():
    assert prepare("bleu", ["a"], [["a", "b"]])["references"] == [["a", "b"]]
    assert prepare("rouge", ["a"], [["a", "b"]])["references"] == ["a"]
    assert prepare("meteor", ["a"], [["a", "b"]])["references"] == ["a"]
    assert prepare("bertscore", ["a"], [["a", "b"]]) == {
        "predictions": ["a"], "references": ["a"], "lang": "vi"}
    with pytest.raises(ValueError):
        prepare("bleu", ["a"], ["a"])
    with pytest.raises(ValueError):
        prepare("bleu", ["a", "b"], [["a"]])
    with pytest.raises(ValueError):
        prepare("bleu", ["a"], [[]])

    calls = []
    class Metric:
        def __init__(self, name):
            self.name = name
        def compute(self, **kwargs):
            calls.append((self.name, kwargs))
            if self.name == "meteor":
                raise RuntimeError("metric failed")
            return {"bleu": {"bleu": 0.5},
                    "rouge": {"rougeL": 0.6},
                    "bertscore": {"f1": [0.7]}}[self.name]
    scores, errors = compute(["bleu", "rouge", "meteor", "bertscore"],
                             ["a"], [["a", "b"]], Metric)
    assert scores == {"bleu": 0.5, "rougeL": 0.6, "bertscore_f1": 0.7}
    assert "meteor" in errors and len(calls) == 4
    assert calls[0][1]["references"] == [["a", "b"]]
    assert calls[1][1]["references"] == ["a"]
    assert calls[3][1]["references"] == ["a"]

    def broken(name):
        raise OSError("không tải được")
    scores, errors = compute(["meteor"], ["a"], [["a"]], broken)
    assert scores == {} and "không tải được" in errors["meteor"]


@pytest.mark.parametrize("sentence, expected", [
    ("Đại học Công nghệ Thông tin là nơi học tập.", "Đại học Công nghệ Thông tin"),
    ("Đại học Công nghệ Thông tin có chương trình đào tạo.",
     "Đại học Công nghệ Thông tin"),
    ("Nhóm ở Đại học Stanford nghiên cứu.", "Đại học Stanford"),
    ("Tại Thành phố Hồ Chí Minh, sinh viên học tập.", "Thành phố Hồ Chí Minh"),
    ("Đại học Quốc gia Thành phố Hồ Chí Minh có nhiều trường thành viên.",
     "Đại học Quốc gia Thành phố Hồ Chí Minh"),
    ("Sau đó, Nguyễn Văn An đến Hà Nội.", "Nguyễn Văn An"),
])
def test_vietnamese_multiword_names(monkeypatch, sentence, expected):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    assert (expected, "name") in answers.extract(sentence)


def test_resume_precision_is_compared():
    import ast
    source = (root / "training" / "train.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    tuples = [node for node in ast.walk(tree) if isinstance(node, ast.Tuple)]
    assert any(any(isinstance(item, ast.Constant) and item.value == "precision"
                   for item in node.elts) for node in tuples)


def test_human_eval_rejects_bad_csv():
    row = {"id": "1", **{c: "2" for c in CRITERIA}}
    for first, second in [([row, row], [row]), ([{**row, "id": ""}], [row]),
                          ([{**row, "clarity": "5"}], [row]), ([row], [{**row, "id": "2"}])]:
        with pytest.raises(ValueError):
            summarize(first, second)
    assert kappa([2, 2], [2, 2]) is None


def test_empty_split():
    with pytest.raises(ValueError):
        check_rows("train", [])


def pdf(text):
    stream = f"BT /F1 10 Tf 20 700 Td ({text}) Tj ET"
    objs = ["<</Type/Catalog/Pages 2 0 R>>", "<</Type/Pages/Kids[3 0 R]/Count 1>>",
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 900 800]/Contents 4 0 R"
            "/Resources<</Font<</F1 5 0 R>>>>>>",
            f"<</Length {len(stream)}>>stream\n{stream}\nendstream",
            "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, offsets = "%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{n:010d} 00000 n \n" for n in offsets)
    out += f"trailer\n<</Size {len(objs) + 1}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF"
    return out.encode()


def test_pdf_upload():
    text = "Road A is 3 km long. Road B is 5 km long. Road C is 8 km long. Road D is 9 km long today."
    r = TestClient(main.app).post("/quiz", files={"file": ("a.pdf", pdf(text))})
    assert r.status_code == 200 and r.json()["mode"] == "demo"


def test_frontend_submit(monkeypatch):
    import requests
    from streamlit.testing.v1 import AppTest

    class Reply:
        ok = True

        def json(self):
            return {"score": 1, "total": 1, "results": [
                {"is_correct": True, "correct": 0, "evidence": "e", "explanation": "x"}]}
    monkeypatch.setattr(requests, "post", lambda *a, **k: Reply())
    app = AppTest.from_file(str(root / "frontend" / "app.py"))
    app.session_state["quiz"] = {"id": "1", "mode": "demo", "questions": [
        {"question": "q", "options": list("abcd"), "warnings": []}]}
    app.run()
    next(b for b in app.button if b.label == "Nộp bài").click().run()
    assert not app.exception and app.metric[0].value == "1/1"
