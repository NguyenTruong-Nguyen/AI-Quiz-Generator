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
    assert result["text"] == "Page one first.\n\nPage one second.\nPage two content."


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
    assert document.extract_text("report.pdf", b"mock") == "First page.\n\nThird page."
