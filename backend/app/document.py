import io
import re
import unicodedata

import pdfplumber


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ỸĐ0-9])")
_ABBREVIATIONS = {
    "tp", "ts", "ths", "pgs", "gs", "bs", "kts", "ks", "nxb", "vd", "vv",
}

def _page_word_lines(page):
    try:
        words = page.extract_words(x_tolerance=3, y_tolerance=3, keep_blank_chars=False)
    except Exception:
        return None
    if not words:
        return None
    try:
        ordered = sorted(words, key=lambda word: (float(word["top"]), float(word["x0"])))
        lines = []
        for word in ordered:
            top = float(word["top"])
            if not lines or abs(top - lines[-1][0]) > 3.5:
                lines.append((top, [word]))
            else:
                lines[-1][1].append(word)
        return [sorted(line, key=lambda word: float(word["x0"])) for _, line in lines]
    except (KeyError, TypeError, ValueError):
        return None


def _split_word_line(words, minimum_gap):
    if len(words) < 2:
        return None
    gaps = [float(words[index + 1]["x0"]) - float(words[index]["x1"])
            for index in range(len(words) - 1)]
    split_at = max(range(len(gaps)), key=gaps.__getitem__)
    if gaps[split_at] < minimum_gap:
        return None
    left, right = words[:split_at + 1], words[split_at + 1:]
    left_text = " ".join(word["text"] for word in left).strip()
    right_text = " ".join(word["text"] for word in right).strip()
    if not left_text or not right_text:
        return None
    return {
        "left": left_text,
        "right": right_text,
        "left_x": float(left[0]["x0"]),
        "right_x": float(right[0]["x0"]),
        "left_count": len(left),
        "right_count": len(right),
    }


def _is_glossary_header(left, right):
    return (" ".join(left.casefold().split()) == "thuật ngữ"
            and " ".join(right.casefold().split()) == "giải thích")


def _right_column_continuation(words, right_x, tolerance):
    if not words:
        return False
    first_x = float(words[0]["x0"])
    return abs(first_x - right_x) <= tolerance


def _reconstruct_glossary_page(page):
    """Return reconstructed page text only when aligned glossary evidence is strong."""
    lines = _page_word_lines(page)
    if not lines:
        return None
    page_width = float(getattr(page, "width", 0) or max(
        float(word["x1"]) for line in lines for word in line))
    minimum_gap = max(42.0, page_width * 0.07)
    alignment_tolerance = max(8.0, page_width * 0.025)

    splits = []
    for index, words in enumerate(lines):
        split = _split_word_line(words, minimum_gap)
        if split is None:
            continue
        split["index"] = index
        split["header"] = _is_glossary_header(split["left"], split["right"])
        split["data"] = (not split["header"] and split["left_count"] <= 6
                         and split["right_count"] >= 3)
        if split["header"] or split["data"]:
            splits.append(split)

    data_splits = [split for split in splits if split["data"]]
    if len(data_splits) < 3:
        return None

    clusters = {}
    for anchor in data_splits:
        members = tuple(sorted(
            split["index"] for split in data_splits
            if abs(split["left_x"] - anchor["left_x"]) <= alignment_tolerance
            and abs(split["right_x"] - anchor["right_x"]) <= alignment_tolerance
        ))
        if len(members) >= 3:
            clusters[members] = anchor
    if not clusters:
        return None
    largest = max(len(members) for members in clusters)
    best = [(members, anchor) for members, anchor in clusters.items()
            if len(members) == largest]
    if len(best) != 1:
        return None
    member_indexes, anchor = best[0]
    headers = [split for split in splits if split["header"]
               and abs(split["left_x"] - anchor["left_x"]) <= alignment_tolerance
               and abs(split["right_x"] - anchor["right_x"]) <= alignment_tolerance]
    start = min((*member_indexes, *(split["index"] for split in headers)))
    end = max((*member_indexes, *(split["index"] for split in headers)))

    right_only_indexes = set()
    for index in range(start, end + 1):
        if index in member_indexes or any(split["index"] == index for split in headers):
            continue
        if _split_word_line(lines[index], minimum_gap) is None and _right_column_continuation(
                lines[index], anchor["right_x"], alignment_tolerance):
            right_only_indexes.add(index)
        else:
            return None
    while (end + 1 < len(lines)
           and _split_word_line(lines[end + 1], minimum_gap) is None
           and _right_column_continuation(lines[end + 1], anchor["right_x"],
                                          alignment_tolerance)):
        end += 1
        right_only_indexes.add(end)

    if not headers and not right_only_indexes:
        return None

    split_by_index = {split["index"]: split for split in splits}
    entries = []
    current = None
    for index in range(start, end + 1):
        split = split_by_index.get(index)
        if split is not None and split["header"]:
            continue
        if split is not None and index in member_indexes:
            current = {"term": split["left"], "definition": [split["right"]]}
            entries.append(current)
        elif index in right_only_indexes and current is not None:
            current["definition"].append(" ".join(word["text"] for word in lines[index]))
        else:
            return None
    if len(entries) < 3:
        return None

    reconstructed = []
    for index, words in enumerate(lines):
        if index == start:
            reconstructed.extend(
                f"{entry['term']}: {' '.join(entry['definition'])}" for entry in entries
            )
        if start <= index <= end:
            continue
        reconstructed.append(" ".join(word["text"] for word in words))
    return "\n".join(reconstructed)


def _extract_page_text(page):
    text = page.extract_text() or ""
    reconstructed = _reconstruct_glossary_page(page)
    return reconstructed if reconstructed is not None else text


def extract_text(name, data):
    if name.lower().endswith(".pdf"):
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return "\n\f\n".join(_extract_page_text(page) for page in pdf.pages)
    if name.lower().endswith(".txt"):
        return data.decode("utf-8-sig")
    raise ValueError("Chỉ hỗ trợ file PDF hoặc TXT.")


def clean(text):
    """Normalize text while retaining paragraph, line, and PDF page boundaries."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\f", "\n\n")
    cleaned, blank = [], False
    for line in text.split("\n"):
        normalized = " ".join(line.split())
        if normalized:
            cleaned.append(normalized)
            blank = False
        elif cleaned and not blank:
            cleaned.append("")
            blank = True
    return "\n".join(cleaned).strip()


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
                page_text = _extract_page_text(page)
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

    extracted_text = text if filename.lower().endswith(".txt") else "\n\f\n".join(extracted_pages)
    return {"text": extracted_text, "sources": sources}


def _chapter_marker(line):
    match = re.fullmatch(
        r"(?i)chương\s+([0-9]+|[ivxlcdm]+)(?:\s*[:.\-–—]\s*(.+))?", line)
    if not match:
        return None
    title = match.group(2)
    if title and re.search(r"[.!?].+\S", title):
        return None
    if title and not (line[:line.find(title)].rstrip().endswith((":", ".", "-", "–", "—"))
                      or title.isupper()):
        return None
    return f"Chương {match.group(1)}"


def _is_toc_heading(line):
    return bool(re.fullmatch(r"(?i)mục\s+lục(?:\s+nội\s+dung)?", line.strip()))


def _is_numbered_toc_entry(line):
    value = line.strip()
    return bool(re.match(r"^\d+(?:\.\s*\d+)*\.?\s+\S", value)
                and not re.search(r"[.!?]$", value))


def _is_structural_line(line):
    normalized = line.strip()
    if not normalized:
        return False
    if _is_toc_heading(normalized):
        return True
    if re.fullmatch(r"\d{1,4}", normalized):
        return True
    if re.search(r"(?:\.{2,}|…+)\s*\d{1,4}\s*$", normalized):
        return True
    # Hierarchical numbering followed by a trailing page number is a common TOC form.
    if re.fullmatch(r"\d+(?:\.\d+)+\.?\s+.+\s+\d{1,4}", normalized):
        return True
    # Numbered subsection headings and all-caps numbered section headings.
    if ((not re.search(r"[.!?]$", normalized)
             and re.match(r"^\d+(?:\.\d+)+\.?\s+\S", normalized))
            or re.fullmatch(r"\d+\.?\s+[A-ZÀ-ỸĐ0-9][A-ZÀ-ỸĐ0-9\s:–—-]*", normalized)):
        return True
    return False


def _plain_toc_entry(line):
    match = re.fullmatch(r"(.+?)\s+(\d{1,4})", line.strip())
    return bool(match and re.search(r"[^\W\d_]", match.group(1), re.UNICODE)
                and not re.search(r"[.!?]$", match.group(1)))


def _is_incomplete_fragment(sentence):
    value = sentence.strip()
    return bool(re.match(r"^(?:_{2,}|…|\.{3})", value)
                or re.search(r"(?:…|\.{3})\s*$", value))


def _is_uppercase_heading(line):
    value = line.strip()
    return (len([character for character in value if character.isalpha()]) >= 2
            and value.isupper() and not re.search(r"[.!?]$", value))


def _bullet_text(line):
    match = re.match(r"^\s*(?:[•▪●]|[-–])\s+(.+?)\s*$", line)
    return match.group(1) if match else None


_LINE_CONTINUATIONS = {
    "à", "bằng", "cho", "của", "do", "để", "được", "hoặc", "khi", "là", "như",
    "trên", "trong", "từ", "và", "với",
}


def _line_ends_abbreviation(line):
    match = re.search(r"(?:^|\s)([\w.]+)\.$", line.strip(), re.UNICODE)
    return bool(match and match.group(1).replace(".", "").casefold() in _ABBREVIATIONS)


def _starts_new_line_sentence(previous, current):
    previous = previous.rstrip()
    if previous.endswith(":") or _line_ends_abbreviation(previous):
        return False
    if re.search(r"[.!?][\"'”’)]*$", previous):
        return True
    words = re.findall(r"[^\W_]+", previous.casefold(), flags=re.UNICODE)
    if (current[:1].isupper() and words and words[-1] not in _LINE_CONTINUATIONS
            and not previous.endswith(("-", "–", "—"))):
        return True
    return False


def _without_repeated_page_marginalia(text):
    """Drop a short exact line only when it repeats at page edges on multiple pages."""
    pages = text.replace("\r\n", "\n").replace("\r", "\n").split("\f")
    edges = []
    for page in pages:
        lines = page.splitlines()
        nonempty = [index for index, line in enumerate(lines) if line.strip()]
        if nonempty:
            edges.append((lines, nonempty[0], nonempty[-1]))
        else:
            edges.append((lines, None, None))

    occurrences = {}
    for page_index, (lines, first, last) in enumerate(edges):
        for line_index in {first, last} - {None}:
            value = " ".join(lines[line_index].split())
            if value and len(value) <= 120:
                occurrences.setdefault(value, set()).add(page_index)
    repeated = {value for value, page_indexes in occurrences.items() if len(page_indexes) >= 2}
    if not repeated:
        return text

    cleaned_pages = []
    for lines, first, last in edges:
        remove = set()
        for line_index in {first, last} - {None}:
            if " ".join(lines[line_index].split()) in repeated:
                remove.add(line_index)
        cleaned_pages.append("\n".join(line for index, line in enumerate(lines)
                                      if index not in remove))
    return "\n\f\n".join(cleaned_pages)


_PAGE_NUMBER_FOOTER = re.compile(
    r"(?i)(?:trang\s+\d{1,4}|.+\|\s*trang\s+\d{1,4})")


def _remove_page_number_footers(text):
    """Remove explicit page-number footers only at page or blank-line edges."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\f" in text:
        pages = text.split("\f")
        cleaned_pages = []
        for page in pages:
            lines = page.splitlines()
            nonempty = [index for index, line in enumerate(lines) if line.strip()]
            edges = {nonempty[0], nonempty[-1]} if nonempty else set()
            cleaned_pages.append("\n".join(
                line for index, line in enumerate(lines)
                if index not in edges or not _PAGE_NUMBER_FOOTER.fullmatch(line.strip())
            ))
        return "\n\f\n".join(cleaned_pages)

    lines = text.splitlines()
    remove = set()
    for index, line in enumerate(lines):
        if not _PAGE_NUMBER_FOOTER.fullmatch(line.strip()):
            continue
        at_start = index == 0 or not lines[index - 1].strip()
        at_end = index == len(lines) - 1 or not lines[index + 1].strip()
        if at_start or at_end:
            remove.add(index)
    return "\n".join(line for index, line in enumerate(lines) if index not in remove)


def _split_sentences(paragraph):
    parts, start = [], 0
    for boundary in _SENTENCE_BOUNDARY.finditer(paragraph):
        prefix = paragraph[start:boundary.start()].rstrip()
        if re.fullmatch(r"\d+(?:\.\d+)*\.", prefix):
            continue
        abbreviation = re.search(r"(?:^|\s)([\w.]+)\.$", prefix, re.UNICODE)
        if abbreviation and abbreviation.group(1).replace(".", "").casefold() in _ABBREVIATIONS:
            continue
        if prefix:
            parts.append(prefix)
        start = boundary.end()
    tail = paragraph[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def sentences(text):
    """Join wrapped prose while keeping headings and structural boundaries distinct."""
    normalized = clean(_remove_page_number_footers(_without_repeated_page_marginalia(text)))
    result, paragraph = [], []

    def flush():
        if not paragraph:
            return
        for sentence in _split_sentences(" ".join(paragraph)):
            chapter = _chapter_marker(sentence)
            if chapter:
                result.append(chapter)
            elif not _is_incomplete_fragment(sentence):
                result.append(sentence)
        paragraph.clear()

    lines = normalized.splitlines()
    toc_lines = set()
    index = 0
    while index < len(lines):
        if _is_toc_heading(lines[index]):
            end = index + 1
            entries = []
            while end < len(lines) and _is_numbered_toc_entry(lines[end]):
                entries.append(end)
                end += 1
            toc_lines.add(index)
            if len(entries) >= 2:
                toc_lines.update(entries)
            index = end if len(entries) >= 2 else index + 1
            continue
        if not _plain_toc_entry(lines[index]):
            index += 1
            continue
        end = index + 1
        while end < len(lines) and _plain_toc_entry(lines[end]):
            end += 1
        if end - index >= 2:
            toc_lines.update(range(index, end))
        index = end

    paragraph_start = True
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            flush()
            paragraph_start = True
            index += 1
            continue
        if index in toc_lines:
            flush()
            paragraph_start = True
            index += 1
            continue
        chapter = _chapter_marker(line)
        if chapter:
            flush()
            result.append(chapter)
            paragraph_start = True
            index += 1
            continue
        if _is_structural_line(line):
            flush()
            paragraph_start = True
            index += 1
            continue

        bullet = _bullet_text(line)
        if bullet is not None:
            flush()
            paragraph.append(bullet)
            paragraph_start = False
            index += 1
            continue

        if _is_uppercase_heading(line) and paragraph_start:
            flush()
            heading = [line]
            next_index = index + 1
            while (next_index < len(lines) and lines[next_index].strip()
                   and _is_uppercase_heading(lines[next_index])):
                heading.append(lines[next_index].strip())
                next_index += 1
            result.append(" ".join(heading))
            paragraph_start = False
            index = next_index
            continue

        if paragraph and _starts_new_line_sentence(paragraph[-1], line):
            flush()
        paragraph.append(line)
        paragraph_start = False
        index += 1
    flush()
    return result


def chunk(text, size=1200):
    """Split by sentences, keeping one-sentence overlap between chunks."""

    def join_sentences(values):
        result = []
        previous_chapter = False
        for index, value in enumerate(values):
            chapter = _chapter_marker(value) is not None
            if index:
                result.append("\n" if chapter or previous_chapter else " ")
            result.append(value)
            previous_chapter = chapter
        return "".join(result)

    chunks, current = [], []
    for s in sentences(text):
        if current and len(" ".join(current + [s])) > size:
            chunks.append(join_sentences(current))
            current = current[-1:]
        current.append(s)
    if current:
        chunks.append(join_sentences(current))
    return chunks
