import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import answers, distractors, pipeline  # noqa: E402
from app.pipeline import build_quiz  # noqa: E402
from app.validator import similar, validate  # noqa: E402


class _AcceptingMCQService:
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
    service = _AcceptingMCQService()
    monkeypatch.setattr(pipeline, "MCQGeminiService", lambda: service)
    return service


def test_answer_extraction_keeps_year_and_proper_name(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)

    assert ("2088", "year") in answers.extract("Chỉ số lưu trữ được ghi nhận vào năm 2088.")
    assert ("Đại học Stanford", "name") in answers.extract(
        "Báo cáo được thực hiện tại Đại học Stanford.")


@pytest.mark.parametrize("phrase", ["Số liệu", "mặt trời", "Chỉ số", "lưu trữ", "chất lượng cao"])
def test_generic_phrase_is_not_a_standalone_answer(monkeypatch, phrase):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: [phrase])

    assert (phrase, "phrase") not in answers.extract(f"{phrase} được nhắc trong tài liệu.")


@pytest.mark.parametrize("phrase", [
    "đơn vị", "lĩnh vực", "thành viên", "hoạt động", "Đại học", "Quốc gia",
])
def test_confirmed_generic_phrase_is_not_a_standalone_answer(monkeypatch, phrase):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: [phrase])

    assert (phrase, "phrase") not in answers.extract(f"{phrase} được nhắc trong tài liệu.")


@pytest.mark.parametrize("phrase", ["các chỉ số", "số liệu điện"])
def test_generic_phrase_extensions_are_not_standalone_answers(monkeypatch, phrase):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: [phrase])

    assert (phrase, "phrase") not in answers.extract(f"{phrase} được nêu trong báo cáo.")


@pytest.mark.parametrize("phrase", [
    "chỉ số giá", "lưu trữ hồ sơ", "chỉ số lưu trữ cuối kỳ",
    "số liệu điện mặt trời", "lưu trữ dữ liệu cảm biến", "tuabin gió",
    "địa nhiệt", "than đá", "dầu mỏ",
])
def test_specific_technical_phrases_with_generic_words_are_preserved(monkeypatch, phrase):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: [phrase])

    assert (phrase, "phrase") in answers.extract(f"{phrase} được phân tích.")


@pytest.mark.parametrize("phrase", [
    "tài liệu", "hệ thống", "khả năng", "con người", "dự án", "chương trình",
])
def test_new_generic_phrases_are_not_standalone_answers(monkeypatch, phrase):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: [phrase])

    assert (phrase, "phrase") not in answers.extract(f"{phrase} được nhắc đến.")


@pytest.mark.parametrize("phrase", [
    "tài liệu kỹ thuật", "hệ thống lưu trữ", "khả năng lưu trữ",
    "con người lao động", "dự án điện mặt trời", "chương trình đào tạo",
])
def test_specific_phrases_containing_generic_terms_remain_extractable(monkeypatch, phrase):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: [phrase])

    assert (phrase, "phrase") in answers.extract(f"{phrase} được phân tích.")


def test_all_uppercase_document_heading_is_not_a_name_candidate(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    heading = "NĂNG LƯỢNG TÁI TẠO VÀ CHUYỂN DỊCH NĂNG LƯỢNG"
    fragments = ["TÁI TẠO", "VÀ", "CHUYỂN DỊCH", "NĂNG LƯỢNG"]

    names = {answer for answer, kind in answers.extract(heading) if kind == "name"}
    assert heading not in names
    assert names.isdisjoint(fragments)


def test_all_uppercase_known_organization_name_is_preserved(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    organization = "TRƯỜNG ĐẠI HỌC QUỐC GIA HÀ NỘI"

    assert (organization, "name") in answers.extract(organization)


def test_tai_lieu_is_not_extracted_as_a_standalone_phrase(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: ["Tài liệu"])

    assert ("Tài liệu", "phrase") not in answers.extract("Tài liệu được sử dụng.")


def test_roman_century_numeral_is_not_a_name_candidate(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    sentence = "Từ nửa sau thế kỷ XX, năng lượng gió được quan tâm rộng rãi."

    assert ("XX", "name") not in answers.extract(sentence)


def test_overlapping_phrase_candidates_keep_the_longest_independent_phrase(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    sentence = "Chỉ số lưu trữ cuối kỳ được ghi nhận."
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: [
        "Chỉ số", "Chỉ số lưu trữ cuối kỳ", "lưu trữ cuối kỳ",
    ])

    phrases = [answer for answer, kind in answers.extract(sentence) if kind == "phrase"]
    assert phrases == ["Chỉ số lưu trữ cuối kỳ"]


@pytest.mark.parametrize(("sentence", "chunks", "complete_phrase", "truncated"), [
    (
        "Công nghệ màng mỏng được nghiên cứu.",
        [("Công nghệ", "N", "B-NP"), ("màng", "N", "B-NP"),
         ("mỏng", "A", "B-AP"), ("được", "V", "B-VP")],
        "Công nghệ màng mỏng", "Công nghệ màng",
    ),
    (
        "Silicon tinh thể hiện được sử dụng rộng rãi.",
        [("Silicon", "N", "B-NP"), ("tinh", "A", "B-AP"),
         ("thể", "N", "B-NP"), ("hiện", "V", "B-VP")],
        "Silicon tinh thể", "Silicon tinh",
    ),
    (
        "Bộ biến tần chuyển đổi dạng điện.",
        [("Bộ", "N", "B-NP"), ("biến", "N", "B-NP"),
         ("tần", "N", "B-NP"), ("chuyển", "N", "B-NP"),
         ("đổi", "N", "B-NP"), ("dạng", "N", "B-NP"),
         ("điện", "N", "B-NP"), (".", "CH", "O")],
        "Bộ biến tần chuyển đổi dạng điện", "biến tần chuyển",
    ),
    (
        "Trung bình độ lớn sai số bình phương trung bình.",
        [("Trung", "N", "B-NP"), ("bình", "N", "B-NP"),
         ("độ", "N", "B-NP"), ("lớn", "A", "B-AP"),
         ("sai số", "N", "B-NP"), ("bình phương", "N", "B-NP"),
         ("trung bình", "N", "B-NP"), (".", "CH", "O")],
        "Trung bình độ lớn sai số bình phương trung bình", "Trung bình độ",
    ),
])
def test_phrase_chunk_spans_keep_complete_terms(monkeypatch, sentence, chunks,
                                                 complete_phrase, truncated):
    monkeypatch.setitem(sys.modules, "underthesea", SimpleNamespace(chunk=lambda _s: chunks))

    phrases = [answer for answer, kind in answers.extract(sentence) if kind == "phrase"]

    assert (complete_phrase, "phrase") in answers.extract(sentence)
    assert truncated not in phrases


@pytest.mark.parametrize("heading", [
    "NĂNG LƯỢNG TÁI TẠO VÀ CHUYỂN DỊCH NĂNG LƯỢNG",
    "6. Lưu trữ năng lượng",
    "7. Lưới điện thông minh",
])
def test_standalone_headings_do_not_produce_answer_candidates(monkeypatch, heading):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _s: ["năng lượng", "lưới điện"])

    assert answers.extract(heading) == []


def test_heading_filter_preserves_factual_sentences_with_same_terms(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", SimpleNamespace(
        chunk=lambda _s: [("Lưu trữ", "N", "B-NP"), ("năng lượng", "N", "B-NP"),
                          ("giúp", "V", "B-VP"), ("ổn định", "A", "B-AP"),
                          ("lưới điện", "N", "B-NP"), (".", "CH", "O")],
        pos_tag=lambda _s: [],
    ))

    assert ("Lưu trữ năng lượng", "phrase") in answers.extract(
        "Lưu trữ năng lượng giúp ổn định lưới điện.")


@pytest.mark.parametrize("acronym", ["MAE", "RMSE", "MAPE"])
def test_standalone_technical_acronyms_remain_identifiable(monkeypatch, acronym):
    monkeypatch.setitem(sys.modules, "underthesea", None)

    assert (acronym, "name") in answers.extract(acronym)


def test_acronym_answers_in_same_kind_lists_are_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)

    found = answers.extract("Các chỉ số dự báo thường gồm MAE, RMSE và MAPE.")
    names = {answer for answer, kind in found if kind == "name"}

    assert names.isdisjoint({"MAE", "RMSE", "MAPE"})


def test_same_kind_candidates_separated_by_semicolon_are_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)

    found = answers.extract("MAE summarizes average error; RMSE emphasizes large error.")

    assert {answer for answer, _kind in found}.isdisjoint({"MAE", "RMSE"})


def test_same_kind_items_before_list_conjunction_are_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: [
        "input voltage", "output current", "ambient temperature", "charge state",
    ])

    found = answers.extract(
        "Monitor tracks input voltage, output current, ambient temperature and charge state.")

    assert not any(kind == "phrase" for _answer, kind in found)


def test_question_and_unpunctuated_fragments_are_not_evidence_candidates(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: ["solar energy"])

    assert answers.extract("Which source value is reported?") == []
    assert not answers.is_candidate_sentence("Which source value is reported?")
    assert not answers.is_candidate_sentence("Solar energy 2030")
    assert answers.is_candidate_sentence("Solar energy reached 2030.")
    assert not answers._is_standalone_phrase("cần thiết kế")


def test_glossary_term_is_extracted_and_recognized_for_priority(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: [])
    sentence = "Biogas: a gas mixture produced from organic matter."

    assert answers.extract(sentence) == [("Biogas", "phrase")]
    assert answers.is_definition_term(sentence, "Biogas")


def test_legacy_mode_prioritizes_glossary_terms_with_serial_generation(
        monkeypatch, _inject_fake_mcq_service):
    monkeypatch.setenv("MCQ_FAST_MODE", "0")
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: [])
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)
    definition = "Biogas: a gas mixture produced from organic matter."
    year_fact = "Value was recorded in n" + chr(259) + "m 2020."
    assert ("2020", "year") in answers.extract(year_fact)
    calls = []

    class RecordingGenerator:
        mode = "demo"

        def question(self, context, sentence, answer):
            calls.append((context, sentence, answer))
            return "Which term or value is stated in the source?"

    build_quiz(year_fact + " " + definition, RecordingGenerator(), 1)

    assert _inject_fake_mcq_service.candidates[0]["correct_answer"] == "Biogas"
    assert calls[0][1:] == (definition, "Biogas")


def test_pipeline_skips_question_and_unpunctuated_table_row(monkeypatch,
                                                           _inject_fake_mcq_service):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    monkeypatch.setattr(answers, "_phrases", lambda _sentence: [])
    question = "Which result was recorded in n" + chr(259) + "m 2020?"
    table_row = "Solar output in year 2021"
    fact = "Solar output reached n" + chr(259) + "m 2022."
    calls = []

    class RecordingGenerator:
        mode = "demo"

        def question(self, context, sentence, answer):
            calls.append((context, sentence, answer))
            return "Which value is reported in this source?"

    build_quiz("\n".join((question, table_row, fact)), RecordingGenerator(), 5)

    expected_context = " ".join((question, table_row, fact))
    assert calls == [(fact, fact, "2022")]
    assert len(_inject_fake_mcq_service.candidates) == 1
    assert _inject_fake_mcq_service.candidates[0]["context"] == expected_context


def test_sentence_initial_capitalized_word_is_not_automatically_a_name(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)

    names = {answer for answer, kind in answers.extract(
        "Năng lượng tái tạo góp phần giảm phát thải.") if kind == "name"}

    assert "Năng lượng" not in names


def test_numbered_factual_sentence_is_not_filtered_as_a_heading(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", SimpleNamespace(
        chunk=lambda _s: [("Nhiệt độ", "N", "B-NP"), ("tăng", "V", "B-VP"),
                          ("lên", "V", "I-VP"), (".", "CH", "O")],
        pos_tag=lambda _s: [],
    ))

    assert answers.extract("1.1. Nhiệt độ tăng lên trong quá trình thử nghiệm.")


def test_valid_organization_and_person_names_remain_name_candidates(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)

    found = answers.extract("Nguyễn Văn An làm việc tại Đại học Stanford.")

    assert ("Nguyễn Văn An", "name") in found
    assert ("Đại học Stanford", "name") in found


@pytest.mark.parametrize("organization", [
    "Đại học Stanford", "Trường Đại học Quốc gia Hà Nội", "Viện Pasteur",
    "Ngân hàng Á Châu",
])
def test_supported_organization_prefixes_remain_name_candidates(monkeypatch, organization):
    monkeypatch.setitem(sys.modules, "underthesea", None)

    assert (organization, "name") in answers.extract(f"{organization} là một tổ chức.")


def test_university_name_with_optional_truong_prefix_is_deduplicated(monkeypatch):
    monkeypatch.setitem(sys.modules, "underthesea", None)
    sentence = "Trường Đại học Quốc gia Hà Nội là một trường đại học lớn."

    names = [name for name, kind in answers.extract(sentence) if kind == "name"]

    assert names == ["Trường Đại học Quốc gia Hà Nội"]


def test_name_category_rejects_demonstratives_generic_and_uncertain_labels():
    assert distractors._category("Đại học Stanford", "name") == "org"
    assert distractors._category("Thành phố Hà Nội", "name") == "place"
    assert distractors._category("Đại học này", "name") is None
    assert distractors._category("Hà Nội", "name") is None
    assert distractors._category("Việt Nam", "name") is None
    for label in ("đơn vị", "lĩnh vực", "nhân lực", "trung tâm", "thành viên", "tổ chức"):
        assert distractors._category(label, "name") is None


def test_organizations_do_not_mix_with_cities_countries_or_uncertain_names(monkeypatch):
    monkeypatch.setattr(distractors.random, "sample", lambda values, count: list(values[:count]))
    pool = [
        ("Hà Nội", "name"), ("Việt Nam", "name"),
        ("Thành phố Hà Nội", "name"), ("Quốc gia Việt Nam", "name"),
        ("Đại học này", "name"), ("đơn vị", "name"), ("lĩnh vực", "name"),
        ("nhân lực", "name"), ("trung tâm", "name"), ("thành viên", "name"),
        ("tổ chức", "name"),
        ("Đại học Stanford", "name"), ("Viện Pasteur", "name"),
        ("Ngân hàng Á Châu", "name"),
    ]

    result = distractors.make("Trường Đại học Quốc gia Hà Nội", "name", pool)

    assert result == ["Đại học Stanford", "Viện Pasteur", "Ngân hàng Á Châu"]
    assert all(distractors._category(value, "name") == "org" for value in result)


def test_person_names_do_not_mix_with_organization_names(monkeypatch):
    monkeypatch.setattr(distractors.random, "sample", lambda values, count: list(values[:count]))
    pool = [
        ("Trần Thị Mai", "name"), ("Phạm Văn Bình", "name"),
        ("Lê Minh Khoa", "name"), ("Đại học Stanford", "name"),
        ("Viện Pasteur", "name"),
    ]

    result = distractors.make("Nguyễn Văn An", "name", pool)

    assert result == ["Trần Thị Mai", "Phạm Văn Bình", "Lê Minh Khoa"]
    assert all(distractors._category(value, "name") == "person" for value in result)


def test_place_names_do_not_mix_with_organization_names(monkeypatch):
    monkeypatch.setattr(distractors.random, "sample", lambda values, count: list(values[:count]))
    pool = [
        ("Tỉnh Nghệ An", "name"), ("Thành phố Huế", "name"),
        ("Quốc gia Việt Nam", "name"), ("Đại học Stanford", "name"),
        ("Viện Pasteur", "name"),
    ]

    result = distractors.make("Thành phố Hà Nội", "name", pool)

    assert result == ["Tỉnh Nghệ An", "Thành phố Huế", "Quốc gia Việt Nam"]
    assert all(distractors._category(value, "name") == "place" for value in result)


def test_name_selection_returns_none_when_three_same_category_candidates_do_not_exist():
    pool = [
        ("Đại học Stanford", "name"), ("Viện Pasteur", "name"),
        ("Hà Nội", "name"), ("Việt Nam", "name"), ("Đại học này", "name"),
    ]

    assert distractors.make("Trường Đại học Quốc gia Hà Nội", "name", pool) is None


def test_date_year_and_number_categories_remain_compatible():
    assert distractors._category("2024", "year") == "year"
    assert distractors._category("1/2/2024", "date") == "date"
    assert distractors._category("ngày 1 tháng 2 năm 2024", "date") == "date"
    assert distractors._category("3 km", "number") == "number:km"
    assert distractors._category("5 km", "number") == "number:km"
    assert distractors._category("5 người", "number") == "number:người"


@pytest.mark.parametrize("field", [
    "khoa học tự nhiên", "khoa học xã hội", "công nghệ", "kinh tế",
])
def test_known_academic_fields_share_an_exact_semantic_subtype(field):
    assert distractors._category(field, "phrase") == "phrase:academic_field"


@pytest.mark.parametrize("phrase", [
    "trụ sở", "nhân lực", "chất lượng", "trung tâm", "thành viên",
    "nghiên cứu khoa học", "khoa học ứng dụng",
])
def test_unrelated_and_unlisted_phrases_do_not_enter_academic_field_subtype(phrase):
    assert distractors._category(phrase, "phrase") != "phrase:academic_field"


def test_academic_fields_compete_with_each_other_but_not_unrelated_phrases(monkeypatch):
    monkeypatch.setattr(distractors.random, "sample", lambda values, count: list(values[:count]))
    pool = [
        ("trụ sở", "phrase"), ("khoa học xã hội", "phrase"),
        ("nhân lực", "phrase"), ("công nghệ", "phrase"),
        ("kinh tế", "phrase"), ("chất lượng", "phrase"),
    ]

    result = distractors.make("khoa học tự nhiên", "phrase", pool)

    assert result == ["khoa học xã hội", "công nghệ", "kinh tế"]
    assert not set(result) & {"trụ sở", "nhân lực", "chất lượng"}


def test_academic_field_distractors_fail_closed_with_fewer_than_three_matches():
    pool = [
        ("khoa học xã hội", "phrase"), ("công nghệ", "phrase"),
        ("trụ sở", "phrase"), ("nhân lực", "phrase"),
    ]

    assert distractors.make("khoa học tự nhiên", "phrase", pool) is None


@pytest.mark.parametrize("answer,kind,pool,expected", [
    ("1/2/2024", "date", [
        ("2/2/2024", "date"), ("3/2/2024", "date"), ("4/2/2024", "date"),
    ], {"2/2/2024", "3/2/2024", "4/2/2024"}),
    ("3 km", "number", [
        ("4 km", "number"), ("5 km", "number"), ("6 km", "number"),
        ("7 người", "number"),
    ], {"4 km", "5 km", "6 km"}),
])
def test_date_and_number_distractors_keep_matching_specific_categories(
        monkeypatch, answer, kind, pool, expected):
    monkeypatch.setattr(distractors.random, "sample", lambda values, count: list(values[:count]))

    result = distractors.make(answer, kind, pool)

    assert len(result) == 3
    assert set(result) == expected


def test_distractors_are_unique_same_kind_and_never_include_answer(monkeypatch):
    monkeypatch.setattr(distractors.random, "sample", lambda values, count: list(values[:count]))
    pool = [
        ("2006", "year"), ("2006", "year"), ("2007", "year"),
        ("2008", "year"), ("2009", "year"), ("Stanford", "name"),
    ]

    result = distractors.make("2006", "year", pool)

    assert result == ["2007", "2008", "2009"]
    assert "2006" not in result
    assert all((value, "year") in pool for value in result)


def test_exact_duplicate_names_are_removed_case_insensitively(monkeypatch):
    monkeypatch.setattr(distractors.random, "sample", lambda values, count: list(values[:count]))
    pool = [
        ("Nguyễn Văn An", "name"), ("nguyễn văn an", "name"),
        ("Trần Thị Mai", "name"), ("Phạm Văn Bình", "name"), ("Lê Minh Khoa", "name"),
    ]

    result = distractors.make("Nguyễn Văn An", "name", pool)

    assert result == ["Trần Thị Mai", "Phạm Văn Bình", "Lê Minh Khoa"]


def test_similar_distinct_organization_names_remain_name_distractors(monkeypatch):
    answer = "Trường Đại học Bách khoa Hà Nội"
    distinct_name = "Trường Đại học Bách khoa Đà Nẵng"
    assert similar(answer, distinct_name) >= 0.85
    monkeypatch.setattr(distractors.random, "sample", lambda values, count: list(values[:count]))
    pool = [
        (distinct_name, "name"), ("Đại học Stanford", "name"),
        ("Viện Pasteur", "name"), ("Ngân hàng Á Châu", "name"),
    ]

    result = distractors.make(answer, "name", pool)

    assert result == [distinct_name, "Đại học Stanford", "Viện Pasteur"]
    assert distinct_name in result


@pytest.mark.parametrize("kind,answer,contained_values,other_values", [
    ("name", "Đại học Stanford",
     ["Stanford", "Viện Nghiên cứu Đại học Stanford"],
     ["Đại học Bách khoa Hà Nội", "Viện Pasteur", "Ngân hàng Á Châu"]),
    ("phrase", "hệ thống lưu trữ",
     ["hệ thống", "cơ sở hệ thống lưu trữ"],
     ["mạng cảm biến", "thiết bị quang học", "nguồn dữ liệu"]),
])
def test_name_and_phrase_containment_candidates_are_rejected(
        monkeypatch, kind, answer, contained_values, other_values):
    monkeypatch.setattr(distractors.random, "sample", lambda values, count: list(values[:count]))
    pool = [(value, kind) for value in contained_values + other_values]
    assert all(similar(answer, value) < 0.85 for value in contained_values)

    result = distractors.make(answer, kind, pool)

    assert result == other_values
    assert not set(contained_values) & set(result)


def test_distractors_reject_generic_and_near_duplicate_phrases(monkeypatch):
    monkeypatch.setattr(distractors.random, "sample", lambda values, count: list(values[:count]))
    pool = [
        ("mặt trời", "phrase"), ("lưu trữ", "phrase"),
        ("hệ thống lưu trữ", "phrase"), ("mạng cảm biến", "phrase"),
        ("thiết bị quang học", "phrase"), ("nguồn dữ liệu", "phrase"),
    ]

    result = distractors.make("hệ thống lưu trữ", "phrase", pool)

    assert result == ["mạng cảm biến", "thiết bị quang học", "nguồn dữ liệu"]
    assert all(value not in {"mặt trời", "lưu trữ", "hệ thống lưu trữ"} for value in result)


def test_distractors_return_none_when_three_source_values_are_not_available():
    assert distractors.make("2006", "year", [("2007", "year"), ("Stanford", "name")]) is None


def test_validator_rejects_question_mismatched_with_its_evidence():
    evidence = "Chỉ số lưu trữ cuối kỳ được ghi nhận vào năm 2088."
    item = {
        "question": "Số liệu điện mặt trời được ghi vào năm nào?",
        "options": ["2088", "2020", "2021", "2022"],
        "correct": 0,
        "evidence": evidence,
    }

    status, reasons = validate(item, evidence, [], "model")

    assert status == "FAIL"
    assert "câu hỏi không khớp evidence" in reasons


def test_validator_accepts_year_question_grounded_in_its_evidence():
    evidence = "Trường mở vào năm 2006."
    item = {
        "question": "Trường mở vào năm nào?",
        "options": ["2006", "2007", "2008", "2009"],
        "correct": 0,
        "evidence": evidence,
    }

    assert validate(item, evidence, [], "model")[0] == "PASS"


def test_validator_accepts_supported_paraphrase_without_lowering_overlap_threshold():
    evidence = "Trung tâm chính thức đi vào hoạt động vào năm 2006."
    item = {
        "question": "Trung tâm bắt đầu hoạt động chính thức vào năm nào?",
        "options": ["2006", "2007", "2008", "2009"],
        "correct": 0,
        "evidence": evidence,
    }

    assert validate(item, evidence, [], "model")[0] == "PASS"


def test_validator_rejects_answer_leaked_in_question():
    evidence = "Trường mở vào năm 2006."
    item = {
        "question": "Trường mở vào năm 2006 phải không?",
        "options": ["2006", "2007", "2008", "2009"],
        "correct": 0,
        "evidence": evidence,
    }

    assert validate(item, evidence, [], "model")[0] == "FAIL"


def test_validator_preserves_duplicate_question_rejection():
    evidence = "Trường mở vào năm 2006."
    item = {
        "question": "Trường mở vào năm nào?",
        "options": ["2006", "2007", "2008", "2009"],
        "correct": 0,
        "evidence": evidence,
    }

    status, reasons = validate(item, evidence, [item["question"]], "model")

    assert status == "FAIL"
    assert "trùng câu hỏi" in reasons


def test_validator_preserves_warning_for_wrong_option_found_elsewhere():
    evidence = "Trường mở vào năm 2006."
    context = evidence + " Trường mở vào năm 2007."
    item = {
        "question": "Trường mở vào năm nào?",
        "options": ["2006", "2007", "2008", "2009"],
        "correct": 0,
        "evidence": evidence,
    }

    status, reasons = validate(item, context, [], "model")

    assert status == "WARNING"
    assert "đoạn khác có thể ủng hộ phương án sai" in reasons


def test_validator_does_not_flag_distractor_embedded_in_a_longer_phrase():
    evidence = "Hoạt động nghiên cứu góp phần phát triển nguồn nhân lực chất lượng cao."
    item = {
        "question": "Mục tiêu phát triển nào được nêu?",
        "options": ["chất lượng cao", "nhân lực", "trụ sở", "kinh tế"],
        "correct": 0,
        "evidence": evidence,
    }

    status, reasons = validate(item, evidence, [], "demo")

    assert status == "PASS"
    assert "có thể có nhiều đáp án đúng" not in reasons


def test_validator_warns_when_distractor_is_another_explicit_list_item():
    evidence = "Lĩnh vực đào tạo gồm khoa học tự nhiên, khoa học xã hội, y tế và kinh tế."
    item = {
        "question": "Lĩnh vực nào được nêu?",
        "options": ["kinh tế", "khoa học tự nhiên", "trụ sở", "nhân lực"],
        "correct": 0,
        "evidence": evidence,
    }

    status, reasons = validate(item, evidence, [], "demo")

    assert status == "WARNING"
    assert "có thể có nhiều đáp án đúng" in reasons


@pytest.mark.parametrize("question", [
    "Những lĩnh vực đào tạo nào được nêu?",
    "Các thành phố nào có cơ sở đào tạo?",
])
def test_validator_rejects_clear_multiple_item_questions(question):
    evidence = "Lĩnh vực đào tạo được nêu là kinh tế."
    item = {
        "question": question,
        "options": ["kinh tế", "trụ sở", "nhân lực", "chất lượng"],
        "correct": 0,
        "evidence": evidence,
    }

    status, reasons = validate(item, evidence, [], "demo")

    assert status == "FAIL"
    assert "câu hỏi yêu cầu nhiều đáp án" in reasons


def test_validator_keeps_ordinary_single_answer_question():
    evidence = "Lĩnh vực đào tạo được nêu là kinh tế."
    item = {
        "question": "Lĩnh vực đào tạo nào được nêu?",
        "options": ["kinh tế", "trụ sở", "nhân lực", "chất lượng"],
        "correct": 0,
        "evidence": evidence,
    }

    assert validate(item, evidence, [], "model")[0] == "PASS"


def test_validator_uses_quoted_evidence_instead_of_generic_prompt_for_relevance():
    evidence = "Chỉ số lưu trữ cuối kỳ được ghi nhận vào năm 2088."
    quoted = "Chỉ số lưu trữ cuối kỳ được ghi nhận vào năm _____."
    item = {
        "question": f"Thông tin nào được nêu trong câu sau: «{quoted}»?",
        "options": ["2088", "2020", "2021", "2022"],
        "correct": 0,
        "evidence": evidence,
    }

    assert validate(item, evidence, [], "model")[0] == "PASS"


def test_quoted_relevant_sentence_avoids_generic_prompt_overlap_warning():
    evidence = "Trường mở vào năm 2006."
    item = {
        "question": "Thông tin nào được nêu trong câu sau: «Trường mở vào năm _____.»?",
        "options": ["2006", "2007", "2008", "2009"],
        "correct": 0,
        "evidence": evidence,
    }

    status, reasons = validate(item, evidence, [], "model")

    assert status == "PASS"
    assert "câu hỏi ít liên quan đến đoạn văn" not in reasons


def test_validator_still_checks_relevance_of_quoted_evidence():
    evidence = "Trường mở vào năm 2006."
    item = {
        "question": "Thông tin nào được nêu trong câu sau: «Các nhà nghiên cứu công bố kết quả mới.»?",
        "options": ["2006", "2007", "2008", "2009"],
        "correct": 0,
        "evidence": evidence,
    }

    status, reasons = validate(item, evidence, [], "model")

    assert status == "FAIL"
    assert "câu hỏi không khớp evidence" in reasons


def test_validator_preserves_legacy_relevance_warning_for_unquoted_questions():
    evidence = "The central facility opened near Boston."
    item = {
        "question": "Which central institution was described?",
        "options": ["Boston", "Denver", "Paris", "Rome"],
        "correct": 0,
        "evidence": evidence,
    }

    status, reasons = validate(item, evidence, [], "model")

    assert status == "WARNING"
    assert "câu hỏi ít liên quan đến đoạn văn" in reasons


def test_validator_still_rejects_explicitly_listed_multiple_correct_answers():
    evidence = "Hai thành phố lớn là Huế và Vinh."
    item = {
        "question": "Thành phố lớn nào được nêu?",
        "options": ["Huế", "Vinh", "Đà Nẵng", "Cần Thơ"],
        "correct": 0,
        "evidence": evidence,
    }

    assert validate(item, evidence, [], "model")[0] == "FAIL"


class _QuestionGenerator:
    mode = "model"

    def __init__(self, question):
        self.question_text = question
        self.calls = []

    def question(self, context, sentence, answer):
        self.calls.append((context, sentence, answer))
        return self.question_text


def _only_2088_candidate(monkeypatch):
    monkeypatch.setattr(
        pipeline.answers,
        "extract",
        lambda sentence: [("2088", "year")] if "2088" in sentence else [],
    )


def test_pipeline_rejects_mismatched_question_without_reusing_fallback_distractors(
        monkeypatch, _inject_fake_mcq_service):
    evidence = "Chỉ số lưu trữ cuối kỳ được ghi nhận vào năm 2088."
    generator = _QuestionGenerator("Số liệu điện mặt trời được ghi vào năm nào?")
    _only_2088_candidate(monkeypatch)
    monkeypatch.setattr(pipeline.random, "shuffle", lambda _items: None)

    result = build_quiz(evidence, generator, 5)

    assert result == []
    assert generator.calls == [(evidence, evidence, "2088")]
    assert _inject_fake_mcq_service.candidates[0]["question"] == generator.question_text


def test_pipeline_rejects_mismatched_question_with_repeated_answer(monkeypatch):
    evidence = "Chỉ số được ghi vào năm 2088 và được xác nhận lại vào năm 2088."
    generator = _QuestionGenerator("Số liệu điện mặt trời được ghi vào năm nào?")
    _only_2088_candidate(monkeypatch)

    assert build_quiz(evidence, generator, 5) == []


def test_pipeline_rejects_empty_model_question_without_calling_gemini(monkeypatch,
                                                                     _inject_fake_mcq_service):
    evidence = "Chỉ số lưu trữ cuối kỳ được ghi nhận vào năm 2088."
    generator = _QuestionGenerator("")
    _only_2088_candidate(monkeypatch)

    result = build_quiz(evidence, generator, 5)

    assert result == []
    assert _inject_fake_mcq_service.candidates == []


def test_pipeline_keeps_selected_section_in_gemini_candidate_context(
        monkeypatch, _inject_fake_mcq_service):
    text = (
        "Chương 1: Lịch sử. Đã mở vào năm 1998. "
        "Chương 2: Lưu trữ. Chỉ số lưu trữ được ghi vào năm 2020. "
        "Chỉ số lưu trữ được ghi vào năm 2021. "
        "Chỉ số lưu trữ được ghi vào năm 2022. "
        "Chỉ số lưu trữ được ghi vào năm 2023."
    )
    generator = type("DemoGenerator", (), {
        "mode": "demo",
        "question": lambda _self, _context, sentence, answer:
            "Điền vào chỗ trống: " + sentence.replace(answer, "_____"),
    })()

    result = build_quiz(text, generator, 10, requirements="chương 2 lưu trữ")

    assert result
    assert all("Chương 1" not in item["evidence"] for item in result)
    assert _inject_fake_mcq_service.candidates
    assert all("Chương 1" not in item["context"]
               for item in _inject_fake_mcq_service.candidates)
    assert all(item["answer_kind"] == "year"
               for item in _inject_fake_mcq_service.candidates)


def test_existing_build_quiz_call_signature_remains_usable(_inject_fake_mcq_service):
    generator = type("DemoGenerator", (), {
        "mode": "demo",
        "question": lambda _self, _context, sentence, answer:
            "Điền vào chỗ trống: " + sentence.replace(answer, "_____"),
    })()
    text = (
        "Trường mở vào năm 2020. Khoa thành lập vào năm 2021. "
        "Viện hoạt động từ năm 2022. Trung tâm mở cửa năm 2023."
    )

    result = build_quiz(text, generator, 2)

    assert len(result) <= 2
    assert _inject_fake_mcq_service.candidates
