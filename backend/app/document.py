import io
import re
import unicodedata

import pdfplumber


def extract_text(name, data):
    if name.lower().endswith(".pdf"):
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    if name.lower().endswith(".txt"):
        return data.decode("utf-8-sig")
    raise ValueError("Chỉ hỗ trợ file PDF hoặc TXT.")


def clean(text):
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def _paragraphs(text):
    """Return nonblank paragraphs with their one-based extracted-text line range."""
    paragraphs = []
    lines = text.splitlines(keepends=True)
    current = []
    start_line = None
    for line_number, line in enumerate(lines, start=1):
        if line.strip():
            if start_line is None:
                start_line = line_number
            current.append(line)
        elif current:
            paragraphs.append(("".join(current), start_line, line_number - 1))
            current = []
            start_line = None
    if current:
        paragraphs.append(("".join(current), start_line, len(lines)))
    return paragraphs


def extract_document_with_sources(name, data):
    """Extract text plus stable paragraph-level source IDs and locations.

    Source text is the exact paragraph substring returned by pdfplumber or
    decoded from the TXT file, including its original line endings.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("A non-empty filename with a .pdf or .txt extension is required.")
    filename = name
    sources = []
    extracted_pages = []
    if filename.lower().endswith(".pdf"):
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""
                extracted_pages.append(page_text)
                for page_paragraph, (source_text, _, _) in enumerate(_paragraphs(page_text), start=1):
                    sources.append({
                        "source_id": f"pdf-p{page_number:04d}-par{page_paragraph:04d}",
                        "source_text": source_text,
                        "page_number": page_number,
                        "paragraph_number": page_paragraph,
                        "line_start": None,
                        "line_end": None,
                        "source_filename": filename,
                    })
    elif filename.lower().endswith(".txt"):
        text = data.decode("utf-8-sig")
        for paragraph_number, (source_text, line_start, line_end) in enumerate(_paragraphs(text), start=1):
            sources.append({
                "source_id": f"txt-par{paragraph_number:04d}",
                "source_text": source_text,
                "page_number": None,
                "paragraph_number": paragraph_number,
                "line_start": line_start,
                "line_end": line_end,
                "source_filename": filename,
            })
    else:
        raise ValueError("Only PDF or TXT files are supported.")

    extracted_text = text if filename.lower().endswith(".txt") else "\n".join(extracted_pages)
    return {"text": extracted_text, "sources": sources}


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ỸĐ0-9])", text) if s]


def chunk(text, size=1200):
    """Chia theo câu, khoảng `size` ký tự, gối nhau một câu."""
    chunks, current = [], []
    for s in sentences(text):
        if current and len(" ".join(current + [s])) > size:
            chunks.append(" ".join(current))
            current = current[-1:]
        current.append(s)
    if current:
        chunks.append(" ".join(current))
    return chunks
