import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import document  # noqa: E402


def test_txt_source_ids_preserve_exact_paragraph_text_and_line_ranges():
    raw_text = "First line.\r\nStill first paragraph.\r\n\r\nSecond paragraph.\r\n"
    result = document.extract_document_with_sources("notes.txt", raw_text.encode("utf-8"))
    assert result["text"] == document.extract_text("notes.txt", raw_text.encode("utf-8"))
    assert [source["source_id"] for source in result["sources"]] == ["txt-par0001", "txt-par0002"]
    assert result["sources"][0]["source_text"] == "First line.\r\nStill first paragraph.\r\n"
    assert result["sources"][0]["line_start"] == 1
    assert result["sources"][0]["line_end"] == 2
    assert result["sources"][1]["line_start"] == 4
    assert result["sources"][1]["line_end"] == 4
    assert result["sources"][1]["paragraph_number"] == 2
    assert result["sources"][1]["source_filename"] == "notes.txt"


def test_pdf_page_and_paragraph_metadata_are_preserved(monkeypatch):
    pages = [SimpleNamespace(extract_text=lambda: "Page one first.\n\nPage one second."),
             SimpleNamespace(extract_text=lambda: "Page two content.")]

    class FakePdf:
        def __enter__(self):
            return SimpleNamespace(pages=pages)

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(document.pdfplumber, "open", lambda _stream: FakePdf())
    result = document.extract_document_with_sources("report.pdf", b"mock pdf bytes")
    sources = result["sources"]
    assert [source["source_id"] for source in sources] == [
        "pdf-p0001-par0001", "pdf-p0001-par0002", "pdf-p0002-par0001"]
    assert [source["page_number"] for source in sources] == [1, 1, 2]
    assert [source["paragraph_number"] for source in sources] == [1, 2, 1]
    assert [source["paragraph_number"] for source in sources if source["page_number"] == 2] == [1]
    assert sources[1]["source_text"] == "Page one second."
    assert sources[2]["line_start"] is None and sources[2]["line_end"] is None
    assert result["text"] == "Page one first.\n\nPage one second.\n\f\nPage two content."


def test_legacy_extract_text_return_value_is_unchanged():
    assert document.extract_text("notes.txt", b"line one\nline two") == "line one\nline two"


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_txt_line_ranges_support_newline_conventions(newline):
    raw_text = newline.join(["First paragraph line one", "First paragraph line two", "",
                             "Second paragraph", ""])
    result = document.extract_document_with_sources("notes.txt", raw_text.encode("utf-8"))
    assert [(source["line_start"], source["line_end"]) for source in result["sources"]] == [(1, 2), (4, 4)]
    assert [source["paragraph_number"] for source in result["sources"]] == [1, 2]
    assert [source["source_id"] for source in result["sources"]] == ["txt-par0001", "txt-par0002"]


@pytest.mark.parametrize("name", [None, "", "   ", "notes.docx"])
def test_source_extraction_rejects_missing_empty_or_unsupported_filename(name):
    with pytest.raises(ValueError):
        document.extract_document_with_sources(name, b"content")


def test_empty_and_whitespace_only_documents_keep_text_without_sources():
    for text in ("", " \r\n\t\r\n  "):
        result = document.extract_document_with_sources("empty.txt", text.encode("utf-8"))
        assert result == {"text": text, "sources": []}


def test_pdf_whitespace_only_page_has_no_source_paragraphs(monkeypatch):
    pages = [SimpleNamespace(extract_text=lambda: " \n\n\t ")]

    class FakePdf:
        def __enter__(self):
            return SimpleNamespace(pages=pages)

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(document.pdfplumber, "open", lambda _stream: FakePdf())
    assert document.extract_document_with_sources("empty.pdf", b"mock") == {
        "text": " \n\n\t ", "sources": []}


def test_legacy_pdf_extract_text_still_joins_page_text_unchanged(monkeypatch):
    pages = [SimpleNamespace(extract_text=lambda: "First page."),
             SimpleNamespace(extract_text=lambda: ""),
             SimpleNamespace(extract_text=lambda: "Third page.")]

    class FakePdf:
        def __enter__(self):
            return SimpleNamespace(pages=pages)

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(document.pdfplumber, "open", lambda _stream: FakePdf())
    assert document.extract_text("report.pdf", b"mock") == "\n\f\n".join(
        ["First page.", "", "Third page."])


def test_clean_preserves_line_and_paragraph_boundaries():
    text = "  Câu thứ nhất\r\nđược ngắt dòng. \r\n\r\nCâu thứ hai.  "

    assert document.clean(text) == "Câu thứ nhất\nđược ngắt dòng.\n\nCâu thứ hai."
    assert document.sentences(text) == ["Câu thứ nhất được ngắt dòng.", "Câu thứ hai."]


def test_pdf_page_boundary_is_not_joined_into_one_source_sentence(monkeypatch):
    pages = [SimpleNamespace(extract_text=lambda: "Trang một chưa kết thúc"),
             SimpleNamespace(extract_text=lambda: "Trang hai tiếp tục nội dung.")]

    class FakePdf:
        def __enter__(self):
            return SimpleNamespace(pages=pages)

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(document.pdfplumber, "open", lambda _stream: FakePdf())
    text = document.extract_text("report.pdf", b"mock pdf bytes")

    assert "\f" in text
    assert document.sentences(text) == ["Trang một chưa kết thúc", "Trang hai tiếp tục nội dung."]


def test_headings_toc_entries_and_page_numbers_are_not_source_sentences():
    text = (
        "MỤC LỤC\n"
        "1. GIỚI THIỆU ........ 3\n"
        "1.1. Khái niệm ........ 4\n"
        "Mở đầu 5\n"
        "Phạm vi 6\n"
        "CHƯƠNG 1: GIỚI THIỆU\n"
        "1.1. Khái niệm\n"
        "12\n"
        "Định nghĩa này mô tả một khái niệm giáo dục.\n"
    )

    assert document.sentences(text) == [
        "Chương 1", "Định nghĩa này mô tả một khái niệm giáo dục."
    ]


def test_numbered_factual_sentence_with_terminal_punctuation_is_retained():
    assert document.sentences("1.1. Nhiệt độ tăng lên trong quá trình thử nghiệm.") == [
        "1.1. Nhiệt độ tăng lên trong quá trình thử nghiệm."
    ]


def test_valid_short_factual_statement_is_retained():
    assert document.sentences("pH = 7.") == ["pH = 7."]


def test_vietnamese_diacritics_decimal_numbers_and_abbreviations_are_preserved():
    text = "TS. Nguyễn An đo được 3.14 đơn vị.\nTP. Hà Nội ghi nhận kết quả."

    assert document.sentences(text) == [
        "TS. Nguyễn An đo được 3.14 đơn vị.",
        "TP. Hà Nội ghi nhận kết quả.",
    ]


@pytest.mark.parametrize("fragment", [
    "_____ gió 4.",
    "_____ pin cần giám sát nhiệt độ...",
])
def test_obvious_incomplete_placeholder_fragments_are_rejected(fragment):
    assert document.sentences(fragment) == []


def test_two_line_uppercase_title_stays_separate_from_introduction_and_note():
    text = (
        "NĂNG LƯỢNG TÁI TẠO VÀ CHUYỂN DỊCH\n"
        "NĂNG LƯỢNG\n"
        "Tài liệu thử nghiệm tổng hợp cho hệ thống tạo câu hỏi trắc nghiệm.\n"
        "Lưu ý:\n"
        "Các ví dụ trong tài liệu chỉ phục vụ thử nghiệm."
    )

    assert document.sentences(text) == [
        "NĂNG LƯỢNG TÁI TẠO VÀ CHUYỂN DỊCH NĂNG LƯỢNG",
        "Tài liệu thử nghiệm tổng hợp cho hệ thống tạo câu hỏi trắc nghiệm.",
        "Lưu ý: Các ví dụ trong tài liệu chỉ phục vụ thử nghiệm.",
    ]


def test_wrapped_prose_is_joined_but_new_uppercase_line_starts_new_sentence():
    text = (
        "Năng lượng tái tạo được khai thác\n"
        "từ các nguồn tự nhiên.\n"
        "Tài liệu mô tả phương pháp thử nghiệm."
    )

    assert document.sentences(text) == [
        "Năng lượng tái tạo được khai thác từ các nguồn tự nhiên.",
        "Tài liệu mô tả phương pháp thử nghiệm.",
    ]


def test_numbered_toc_entries_are_skipped_without_dropping_numbered_facts():
    text = (
        "Mục lục nội dung\n"
        "1. 1. Khái niệm và lịch sử phát triển\n"
        "2. 2. Năng lượng mặt trời\n"
        "3. 3. Năng lượng gió\n"
        "\n"
        "1.1. Nhiệt độ tăng lên trong quá trình thử nghiệm."
    )

    assert document.sentences(text) == [
        "1.1. Nhiệt độ tăng lên trong quá trình thử nghiệm."
    ]


def test_repeated_page_edge_headers_and_footers_are_filtered():
    text = (
        "TÀI LIỆU THỬ NGHIỆM\nNội dung trang một.\nChân trang cố định"
        "\f"
        "TÀI LIỆU THỬ NGHIỆM\nNội dung trang hai.\nChân trang cố định"
    )

    assert document.sentences(text) == ["Nội dung trang một.", "Nội dung trang hai."]


def test_unique_page_number_footer_is_filtered_at_page_edge():
    text = (
        "Năng lượng mặt trời chuyển đổi ánh sáng thành điện năng.\n"
        "Tài liệu thử nghiệm AI Quiz Generator | Trang 1"
    )

    assert document.sentences(text) == [
        "Năng lượng mặt trời chuyển đổi ánh sáng thành điện năng."
    ]


def test_page_number_footers_with_different_numbers_are_filtered_per_page():
    footer = "Tài liệu thử nghiệm AI Quiz Generator | Trang "
    text = (
        "Nội dung factual ở trang đầu.\n" + footer + "1\f"
        "Nội dung factual ở trang sau.\n" + footer + "2"
    )

    assert document.sentences(text) == [
        "Nội dung factual ở trang đầu.", "Nội dung factual ở trang sau."
    ]


def test_page_number_footer_can_be_removed_after_clean_loses_form_feed():
    text = (
        "Nội dung factual ở trang đầu.\n"
        "Tài liệu thử nghiệm AI Quiz Generator | Trang 1\n\n"
        "Nội dung factual ở trang sau.\n"
        "Tài liệu thử nghiệm AI Quiz Generator | Trang 2"
    )

    assert document.sentences(document.clean(text)) == [
        "Nội dung factual ở trang đầu.", "Nội dung factual ở trang sau."
    ]


def test_legitimate_numbered_sentence_at_page_bottom_is_preserved():
    assert document.sentences("Nhiệt độ tăng lên 5.") == ["Nhiệt độ tăng lên 5."]


def test_sentence_containing_trang_is_not_a_page_footer():
    sentence = "Trang trại điện gió cung cấp năng lượng cho khu vực."

    assert document.sentences(sentence) == [sentence]


def test_observed_repeated_numbering_toc_entries_are_excluded():
    text = (
        "Mục lục nội dung\n"
        "1. 1. Khái niệm và lịch sử phát triển\n"
        "2. 2. Năng lượng mặt trời\n"
        "3. 3. Năng lượng gió\n"
        "CHƯƠNG 1: NĂNG LƯỢNG TÁI TẠO\n"
        "Nguồn năng lượng gió được sử dụng trong thử nghiệm."
    )

    assert document.sentences(text) == [
        "Chương 1", "Nguồn năng lượng gió được sử dụng trong thử nghiệm."
    ]


def test_conventional_dotted_toc_entries_are_excluded():
    text = (
        "Mục lục\n"
        "1. GIỚI THIỆU ........ 3\n"
        "1.1. Lịch sử phát triển ........ 4\n"
        "2. Năng lượng gió ........ 8\n"
        "\n"
        "CHƯƠNG 1: GIỚI THIỆU\n"
        "Nhiệt độ tăng lên trong quá trình thử nghiệm."
    )

    assert document.sentences(text) == [
        "Chương 1", "Nhiệt độ tăng lên trong quá trình thử nghiệm."
    ]


def test_numbered_factual_sentence_outside_toc_remains_valid():
    text = "1.1. Nhiệt độ tăng lên trong quá trình thử nghiệm."

    assert document.sentences(text) == [text]


def test_heading_and_each_bullet_item_remain_separate_source_units():
    text = (
        "Các thành phần và yếu tố cần xem xét\n"
        "• Mô-đun quang điện và tế bào bán dẫn\n"
        "• Bộ biến tần và thiết bị bảo vệ\n"
        "• Góc nghiêng, hướng lắp đặt và bóng che\n"
        "• Vệ sinh, kiểm tra đầu nối và giám sát sản lượng"
    )

    assert document.sentences(text) == [
        "Các thành phần và yếu tố cần xem xét",
        "Mô-đun quang điện và tế bào bán dẫn",
        "Bộ biến tần và thiết bị bảo vệ",
        "Góc nghiêng, hướng lắp đặt và bóng che",
        "Vệ sinh, kiểm tra đầu nối và giám sát sản lượng",
    ]


def test_supported_bullet_markers_each_start_a_separate_item():
    text = (
        "• Mô-đun quang điện\n"
        "- Bộ biến tần\n"
        "– Góc nghiêng\n"
        "▪ Thiết bị bảo vệ\n"
        "● Giám sát sản lượng"
    )

    assert document.sentences(text) == [
        "Mô-đun quang điện", "Bộ biến tần", "Góc nghiêng",
        "Thiết bị bảo vệ", "Giám sát sản lượng",
    ]


def test_wrapped_bullet_lines_remain_one_item():
    text = (
        "• Mô-đun quang điện chuyển đổi bức xạ mặt trời\n"
        "thành dòng điện một chiều, sau đó bộ biến tần đồng bộ nguồn điện."
    )

    assert document.sentences(text) == [
        "Mô-đun quang điện chuyển đổi bức xạ mặt trời thành dòng điện một chiều, "
        "sau đó bộ biến tần đồng bộ nguồn điện."
    ]


def test_bullet_list_does_not_merge_with_following_factual_prose():
    text = (
        "• Bộ biến tần đồng bộ dòng điện đầu ra.\n"
        "Điện áp đầu ra được giám sát trong suốt quá trình vận hành."
    )

    assert document.sentences(text) == [
        "Bộ biến tần đồng bộ dòng điện đầu ra.",
        "Điện áp đầu ra được giám sát trong suốt quá trình vận hành.",
    ]


def test_bullet_items_stay_separate_across_pdf_page_boundary(monkeypatch):
    pages = [
        SimpleNamespace(extract_text=lambda: (
            "Các thành phần cần xem xét\n• Mô-đun quang điện và tế bào bán dẫn"
        )),
        SimpleNamespace(extract_text=lambda: (
            "• Bộ biến tần và thiết bị bảo vệ\nGóc nghiêng ảnh hưởng đến sản lượng."
        )),
    ]

    class FakePdf:
        def __enter__(self):
            return SimpleNamespace(pages=pages)

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(document.pdfplumber, "open", lambda _stream: FakePdf())
    text = document.extract_text("bullets.pdf", b"mock pdf bytes")

    assert document.sentences(text) == [
        "Các thành phần cần xem xét",
        "Mô-đun quang điện và tế bào bán dẫn",
        "Bộ biến tần và thiết bị bảo vệ",
        "Góc nghiêng ảnh hưởng đến sản lượng.",
    ]


def test_hyphenated_prose_is_not_misread_as_a_bullet():
    text = "Năng lượng gió - đặc biệt ngoài khơi - cần thiết bị phù hợp."

    assert document.sentences(text) == [text]


def _coordinate_page(rows, original_text="Original PDF text."):
    words = []
    top = 80.0

    def add_words(value, x, row_top):
        for token in value.split():
            width = max(5.0, len(token) * 5.0)
            words.append({
                "text": token, "x0": x, "x1": x + width,
                "top": row_top, "bottom": row_top + 10,
            })
            x += width + 5.0

    for row in rows:
        kind = row[0]
        if kind == "single":
            add_words(row[1], 70.0, top)
        elif kind == "split":
            add_words(row[1], 70.0, top)
            add_words(row[2], 310.0, top)
        elif kind == "right":
            add_words(row[1], 310.0, top)
        top += 18.0

    return SimpleNamespace(
        width=612,
        extract_text=lambda: original_text,
        extract_words=lambda **_kwargs: words,
    )


def test_coordinate_glossary_reconstructs_one_line_definitions_and_skips_header(monkeypatch):
    page = _coordinate_page([
        ("single", "Bảng thuật ngữ tóm tắt"),
        ("split", "Thuật ngữ", "Giải thích"),
        ("split", "Pin quang điện", "Thiết bị chuyển đổi ánh sáng thành điện năng."),
        ("split", "Tuabin gió", "Thiết bị chuyển động quay nhờ năng lượng của gió."),
        ("split", "MAE", "Sai số tuyệt đối trung bình."),
        ("single", "Nội dung factual tiếp theo."),
    ])

    class FakePdf:
        def __enter__(self):
            return SimpleNamespace(pages=[page])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(document.pdfplumber, "open", lambda _stream: FakePdf())
    text = document.extract_text("glossary.pdf", b"mock pdf bytes")

    assert text.splitlines() == [
        "Bảng thuật ngữ tóm tắt",
        "Pin quang điện: Thiết bị chuyển đổi ánh sáng thành điện năng.",
        "Tuabin gió: Thiết bị chuyển động quay nhờ năng lượng của gió.",
        "MAE: Sai số tuyệt đối trung bình.",
        "Nội dung factual tiếp theo.",
    ]
    assert "Thuật ngữ" not in text and "Giải thích" not in text


def test_coordinate_glossary_joins_wrapped_definition_to_its_term():
    page = _coordinate_page([
        ("split", "Thuật ngữ", "Giải thích"),
        ("split", "Pin quang điện", "Thiết bị chuyển đổi ánh sáng thành điện năng."),
        ("split", "Biến tần", "Thiết bị chuyển đổi dạng điện phù hợp với phụ"),
        ("right", "tải hoặc lưới."),
        ("split", "Biogas", "Hỗn hợp khí sinh ra từ quá trình phân hủy kỵ khí chất hữu cơ."),
    ])

    text = document._extract_page_text(page)

    assert text.splitlines() == [
        "Pin quang điện: Thiết bị chuyển đổi ánh sáng thành điện năng.",
        "Biến tần: Thiết bị chuyển đổi dạng điện phù hợp với phụ tải hoặc lưới.",
        "Biogas: Hỗn hợp khí sinh ra từ quá trình phân hủy kỵ khí chất hữu cơ.",
    ]


def test_reconstructed_glossary_enters_existing_pdf_source_pipeline(monkeypatch):
    page = _coordinate_page([
        ("split", "Thuật ngữ", "Giải thích"),
        ("split", "Pin quang điện", "Thiết bị chuyển đổi ánh sáng thành điện năng."),
        ("split", "Tuabin gió", "Thiết bị chuyển động quay nhờ năng lượng của gió."),
        ("split", "MAE", "Sai số tuyệt đối trung bình."),
    ])

    class FakePdf:
        def __enter__(self):
            return SimpleNamespace(pages=[page])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(document.pdfplumber, "open", lambda _stream: FakePdf())
    extracted = document.extract_document_with_sources("glossary.pdf", b"mock")

    assert extracted["text"].splitlines() == [
        "Pin quang điện: Thiết bị chuyển đổi ánh sáng thành điện năng.",
        "Tuabin gió: Thiết bị chuyển động quay nhờ năng lượng của gió.",
        "MAE: Sai số tuyệt đối trung bình.",
    ]
    assert extracted["sources"][0]["source_id"] == "pdf-p0001-par0001"
    assert "Pin quang điện: Thiết bị chuyển đổi ánh sáng thành điện năng." in (
        extracted["sources"][0]["source_text"])


def test_ordinary_two_column_like_prose_falls_back_to_existing_text():
    original = "Left prose with several explanatory words Right prose with more factual detail."
    page = _coordinate_page([
        ("split", "Left prose contains several explanatory words", "Right prose contains detailed factual information."),
        ("split", "The second left prose line has several words", "The corresponding right prose line has multiple details."),
        ("split", "A third left prose line continues the passage", "A third right prose line continues the passage."),
    ], original_text=original)

    assert document._extract_page_text(page) == original


def test_ambiguous_short_coordinate_table_falls_back_without_dropping_content():
    original = (
        "Thuật ngữ Giải thích\nPin quang điện Thiết bị chuyển đổi ánh sáng.\n"
        "Tuabin gió Thiết bị chuyển động quay."
    )
    page = _coordinate_page([
        ("split", "Thuật ngữ", "Giải thích"),
        ("split", "Pin quang điện", "Thiết bị chuyển đổi ánh sáng."),
        ("split", "Tuabin gió", "Thiết bị chuyển động quay."),
    ], original_text=original)

    assert document._extract_page_text(page) == original
