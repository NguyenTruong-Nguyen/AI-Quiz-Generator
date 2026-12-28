"""Tìm ứng viên đáp án: ngày, năm, số (regex) và tên riêng."""
import re

PATTERNS = [
    ("date", r"\bngày \d{1,2} tháng \d{1,2} năm \d{4}\b|\b\d{1,2}/\d{1,2}/\d{4}\b"),
    ("year", r"(?<=năm )(?:1\d{3}|20\d{2})\b"),
    ("number", r"\b\d+(?:[.,]\d+)*(?: ?%| triệu| tỷ| nghìn| km| người)"),
]


def _capitalized_runs(sentence):
    """Các chuỗi từ viết hoa liền nhau, cho phép nối bằng 'và', 'của'."""
    for segment in re.split(r"[^\w\s]+", sentence):
        run = []
        for word in segment.split() + [""]:
            if word[:1].isupper() or (run and word in ("và", "của")):
                run.append(word)
                continue
            while run and run[-1] in ("và", "của"):
                run.pop()
            if run:
                yield " ".join(run)
            run = []


ORG = ("Đại học", "Trường", "Viện", "Công ty", "Bộ", "Ngân hàng", "Thành phố")
STARTERS = {"Sau", "Trong", "Tại", "Theo", "Năm", "Ông", "Bà", "Khi", "Từ", "Đến",
            "Ngày", "Vào", "Ở", "Nó", "Đây", "Các", "Một", "Những"}
# từ cho biết tên riêng đã kết thúc
STOP = {"được", "là", "vào", "năm", "ở", "tại", "đã", "có", "nghiên", "và", "của",
        "từ", "thành", "công", "phát", "để", "trong", "với"}
GENERIC_PHRASES = {
    "chỉ số", "lưu trữ", "mặt trời", "số liệu", "chất lượng cao",
    "đơn vị", "lĩnh vực", "thành viên", "hoạt động", "đại học", "quốc gia",
    "tài liệu", "hệ thống", "khả năng", "con người", "dự án", "chương trình",
}
_GENERIC_DETERMINERS = {"các", "những", "một", "nhiều"}


def _ends(rest):
    m = re.match(r"\s*(\w+)", rest)
    return not m or m.group(1) in STOP or m.group(1)[0].isupper()


def _canonical_org_name(name):
    """Normalize only the demonstrated optional 'Trường' university prefix."""
    match = re.fullmatch(r"Trường (Đại học .+)", name)
    return match.group(1) if match else name


def _is_roman_numeral(name):
    return bool(re.fullmatch(r"(?i)[ivxlcdm]+", name.strip()))


def _has_known_org_prefix(name):
    normalized = name.casefold()
    return any(normalized.startswith(prefix.casefold() + " ") for prefix in ORG)


def _is_all_caps_heading(sentence):
    value = sentence.strip()
    words = _normalize_phrase(value).split()
    return (len(words) >= 4 and value.isupper()
            and not re.search(r"[.!?]$", value)
            and not _has_known_org_prefix(value))


def _is_standalone_heading(sentence):
    value = sentence.strip()
    if _is_all_caps_heading(value):
        return True
    # Section labels commonly omit terminal punctuation. Requiring a short,
    # unpunctuated numbered line keeps numbered factual sentences intact.
    return bool(re.match(r"^\d+(?:\.\d+)*\.\s+\S", value)
                and not re.search(r"[.!?]$", value)
                and len(value.split()) <= 10)


def _is_acronym(value):
    return bool(re.fullmatch(r"[A-Z][A-Z0-9]{1,7}", value))


def _names(sentence):
    # A known organization/place prefix can be followed by mixed-case
    # multi-syllable Vietnamese names (for example Công nghệ Thông tin).
    for prefix in ORG:
        for m in re.finditer(rf"\b{prefix}((?: [^\W\d_]+)+)", sentence):
            candidates = m.group(1).split()
            words = []
            for i, w in enumerate(candidates):
                # Vietnamese names may contain lowercase syllables inside a
                # title-cased sequence (e.g. "Công nghệ Thông tin"). Keep a
                # lowercase syllable when another title-cased syllable follows.
                if w[0].isupper():
                    words.append(w)
                elif i + 1 < len(candidates) and candidates[i + 1][0].isupper():
                    words.append(w)
                elif w.lower() not in STOP and _ends(" ".join(candidates[i + 1:])):
                    # The final syllable can be lowercase immediately before
                    # a recognized clause boundary such as "là" or "có".
                    words.append(w)
                    break
                else:
                    break
            name = " ".join([prefix] + words)
            if words and _ends(sentence[m.start() + len(name):]):
                yield name
    for name in _capitalized_runs(sentence):
        words = name.split()
        # Do not combine acronym labels into a single proper name, e.g. the
        # two metrics in "RMSE và MAPE". Each acronym is emitted below.
        if sum(_is_acronym(word) for word in words) >= 2 and all(
                _is_acronym(word) or word in ("và", "của") for word in words):
            continue
        start = sentence.find(name)
        if words[0] in STARTERS:
            words, start = words[1:], start + len(words[0]) + 1
        name = " ".join(words)
        # một từ: không ở đầu câu và không phải mở đầu của từ ghép
        if len(words) >= 2 or (words and start > 0 and name not in ORG
                               and _ends(sentence[start + len(name):])):
            yield name
    for match in re.finditer(r"\b[A-Z][A-Z0-9]{1,7}\b", sentence):
        yield match.group()
    try:
        from underthesea import pos_tag
    except ImportError:
        return
    for i, (word, tag) in enumerate(pos_tag(sentence)):
        if tag == "Np" and i > 0 and word not in STARTERS:
            yield word


def extract(sentence):
    if sentence.rstrip().endswith("?"):
        return []
    if _is_standalone_heading(sentence):
        return []
    definition = _definition_parts(sentence)
    if definition:
        term = definition[0]
        return [(term, "name" if _is_acronym(term) else "phrase")]
    found, taken = [], []
    for kind, pattern in PATTERNS:
        for m in re.finditer(pattern, sentence):
            if not any(m.group() in t for t in taken):
                found.append((m.group(), kind))
                taken.append(m.group())
    all_caps_heading = _is_all_caps_heading(sentence)
    names, name_indexes = [], {}
    for name in _names(sentence):
        if all_caps_heading or _is_roman_numeral(name):
            continue
        canonical = _canonical_org_name(name)
        if canonical in name_indexes:
            index = name_indexes[canonical]
            if len(name) > len(names[index]):
                names[index] = name
            continue
        name_indexes[canonical] = len(names)
        names.append(name)
    for name in names:
        if not any(name in t for t in taken):
            found.append((name, "name"))
            taken.append(name)
    phrases = {}
    for phrase in _phrases(sentence) or ():
        if not isinstance(phrase, str) or not _is_standalone_phrase(phrase):
            continue
        normalized = _normalize_phrase(phrase)
        if normalized and phrase in sentence:
            phrases.setdefault(normalized, phrase)
    ordered_phrases = sorted(
        phrases.values(), key=lambda phrase: (-len(_normalize_phrase(phrase).split()),
                                               -len(phrase), sentence.find(phrase)))
    accepted_phrases = []
    for phrase in ordered_phrases:
        normalized = _normalize_phrase(phrase)
        if any(_phrase_contains(_normalize_phrase(value), normalized)
               or _phrase_contains(normalized, _normalize_phrase(value))
               for value in taken + accepted_phrases):
            continue
        accepted_phrases.append(phrase)
    for phrase in accepted_phrases:
        found.append((phrase, "phrase"))
        taken.append(phrase)
    return _remove_same_kind_list_items(sentence, found)[:8]


_DEFINITION_OPENERS = {
    "this", "that", "these", "those", "it", "here", "why", "how", "what",
    "which", "who", "when", "where", "because", "therefore", "đây", "đó",
    "này", "vì", "tại", "theo",
}
_DEFINITION_OPENERS.update({
    "can", "need", "consider", "avoid", "do", "should", "must",
    "\u0063\u1ea7n", "\u006b\u0068\u00f4ng", "\u006e\u00ean", "\u0068\u00e3y",
})


def _definition_parts(sentence):
    """Return a concise label and definition from a glossary-style sentence."""
    match = re.match(r"^\s*(?P<term>[^:;.!?]{1,80}):\s*(?P<definition>\S.*)$", sentence)
    if not match:
        return None
    term = match.group("term").strip(" \t-–—")
    definition = match.group("definition").strip()
    words = _normalize_phrase(term).split()
    definition_words = _normalize_phrase(definition).split()
    if (not 1 <= len(words) <= 5 or not 2 <= len(definition_words)
            or definition_words[0] in _DEFINITION_OPENERS
            or re.match(r"^\d+(?:\.\d+)*\s", term)):
        return None
    return term, definition


def is_definition_term(sentence, answer):
    definition = _definition_parts(sentence)
    return bool(definition and _normalize_phrase(definition[0]) == _normalize_phrase(answer))


def is_candidate_sentence(sentence):
    """Reject questions and unpunctuated title/table fragments as evidence."""
    if (sentence.rstrip().endswith("?") or "|" in sentence
            or _is_standalone_heading(sentence)):
        return False
    if _definition_parts(sentence):
        return True
    return bool(re.search(r"[.!?][\"'”’)]*$", sentence.rstrip()))


_LIST_CONJUNCTION = re.compile(r"\b(?:and|or|v\u00e0|ho\u1eb7c)\b", re.IGNORECASE)
_LIST_INTRODUCER = re.compile(
    r"\b(?:include|includes|including|such as|consist of|comprise|comprises|"
    r"g\u1ed3m|bao g\u1ed3m|ch\u1eb3ng h\u1ea1n|v\u00ed d\u1ee5|li\u1ec7t k\u00ea)\b",
    re.IGNORECASE,
)

def _remove_same_kind_list_items(sentence, candidates):
    """Remove candidates that occur in two or more coordinated same-kind items."""
    listed_answers = set()
    separators = list(_LIST_CONJUNCTION.finditer(sentence))
    separators.extend(re.finditer(r";", sentence))
    for match in separators:
        left = _normalize_phrase(sentence[:match.start()])
        right = _normalize_phrase(sentence[match.end():])
        left_by_kind, right_by_kind = {}, {}
        for answer, kind in candidates:
            normalized_answer = _normalize_phrase(answer)
            if _phrase_contains(left, normalized_answer):
                left_by_kind.setdefault(kind, set()).add(answer)
            if _phrase_contains(right, normalized_answer):
                right_by_kind.setdefault(kind, set()).add(answer)
        for kind in left_by_kind.keys() | right_by_kind.keys():
            left_answers = left_by_kind.get(kind, set())
            right_answers = right_by_kind.get(kind, set())
            if right_answers or len(left_answers) >= 2:
                listed_answers.update(left_answers)
                listed_answers.update(right_answers)

    introducer = _LIST_INTRODUCER.search(sentence)
    if introducer:
        suffix = _normalize_phrase(sentence[introducer.end():])
        later_by_kind = {}
        for answer, kind in candidates:
            if _phrase_contains(suffix, _normalize_phrase(answer)):
                later_by_kind.setdefault(kind, set()).add(answer)
        for answers_of_kind in later_by_kind.values():
            if len(answers_of_kind) >= 2:
                listed_answers.update(answers_of_kind)

    # Bare short lines can express a list without a conjunction or a verb.
    words = set(_normalize_phrase(sentence).split())
    if len(words) <= 12:
        for kind in {kind for _answer, kind in candidates}:
            same_kind = {answer for answer, candidate_kind in candidates
                         if candidate_kind == kind}
            if len(same_kind) < 2:
                continue
            covered = set().union(*(
                set(_normalize_phrase(answer).split()) for answer in same_kind))
            if words and len(words & covered) / len(words) >= 0.9:
                listed_answers.update(same_kind)
    return [(answer, kind) for answer, kind in candidates if answer not in listed_answers]


def _normalize_phrase(value):
    return " ".join(re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE))


def _phrase_contains(whole, part):
    return bool(part) and f" {part} " in f" {whole} "


def _is_standalone_phrase(phrase):
    normalized = _normalize_phrase(phrase)
    words = normalized.split()
    if not 2 <= len(words) <= 12 or normalized in GENERIC_PHRASES:
        return False
    if words[0] in _FRAGMENT_EDGE_WORDS or words[-1] in _FRAGMENT_EDGE_WORDS:
        return False
    # A determiner does not make a generic head phrase independently useful.
    if words[0] in _GENERIC_DETERMINERS and " ".join(words[1:]) in GENERIC_PHRASES:
        return False
    # This source phrase is too generic on its own. A broad head-plus-modifier
    # rule would also remove valid compounds such as "chỉ số giá" or "lưu trữ hồ sơ".
    if normalized == "số liệu điện":
        return False
    return True


_FRAGMENT_EDGE_WORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for",
    "with", "from", "by", "is", "are", "was", "were", "vÃ ", "hoáº·c",
    "cá»§a", "cho", "trong", "vá»›i", "tá»«", "Ä‘áº¿n", "khi", "lÃ ", "Ä‘Æ°á»£c",
    "theo", "vá»", "táº¡i", "nÃ y", "Ä‘Ã³", "can", "could", "should",
    "must", "may", "might", "will", "would", "\u0063\u1ea7n", "\u0111\u00e3",
    "\u0111\u0061\u006e\u0067", "\u006e\u00ean", "\u0073\u1ebd",
    "\u0070h\u1ea3i", "\u0063\u00f3 th\u1ec3",
}


def _phrases(sentence):
    """Return complete adjacent noun/adjective spans from Underthesea chunks."""
    try:
        from underthesea import chunk
    except ImportError:
        return
    span = []

    def emit_span():
        # Adjacent NP and AP chunks often form one useful Vietnamese term
        # (for example, noun + adjective). Emit bounded subspans so longer
        # complete forms are available to extract()'s longest-first filter.
        pieces = " ".join(span).split()
        for start in range(len(pieces)):
            for end in range(start + 2, min(len(pieces), start + 12) + 1):
                yield " ".join(pieces[start:end])

    for word, pos, tag in chunk(sentence) + [("", "", "O")]:
        eligible = tag in ("B-NP", "I-NP", "B-AP", "I-AP") and pos not in ("P", "L", "M")
        if not eligible and span:
            yield from emit_span()
            span = []
        if eligible:
            span.append(word)
