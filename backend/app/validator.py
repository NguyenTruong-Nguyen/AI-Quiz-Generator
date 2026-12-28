import re
from difflib import SequenceMatcher

# PASS và WARNING được đưa vào quiz (WARNING hiển thị cho người dùng), FAIL bị loại
ALLOWED = {"PASS", "WARNING"}
_ALIGNMENT_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "by", "did", "does", "for", "from",
    "in", "is", "it", "of", "on", "the", "this", "to", "was", "were", "what",
    "when", "where", "which", "how", "many", "much", "with", "các", "cho", "có",
    "của", "đã", "được", "gì", "ghi", "hoặc", "khi", "là", "nào", "này", "nhận",
    "năm", "ngày", "người", "sau", "số", "tháng", "thì", "theo", "trong", "từ",
    "và", "vào", "về", "với", "bao", "nhiêu", "lâu", "thông", "tin", "giá", "trị",
}


def similar(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _norm(text):
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _content_terms(text):
    return set(_norm(text).split()) - _ALIGNMENT_STOP_WORDS


def _standalone_list_occurrence(text, phrase):
    """Return true only when a phrase occurs as a visibly separate list item."""
    normalized_text = " ".join(text.casefold().split())
    normalized_phrase = " ".join(phrase.casefold().split())
    pattern = rf"(?<!\w){re.escape(normalized_phrase)}(?!\w)"
    for match in re.finditer(pattern, normalized_text):
        before = normalized_text[:match.start()].rstrip()
        after = normalized_text[match.end():].lstrip()
        left_is_item_boundary = (
            not before or before[-1] in ":,;([{"
            or re.search(r"\b(?:gồm|bao gồm|là|như)$", before)
        )
        right_is_item_boundary = (
            not after or after[0] in ".,;:)]}"
            or re.match(r"(?:và|hoặc|cùng)\b", after)
        )
        if left_is_item_boundary and right_is_item_boundary:
            return True
    return False


def _asks_for_multiple_items(question):
    normalized = _norm(question)
    return bool(re.search(r"\b(?:những|các)\b.+\bnào\b", normalized))


def _relevance_text(question):
    quoted = re.search(r"«([^»]*)»", question)
    return quoted.group(1) if quoted else question


def _answer_type(answer, evidence):
    if re.fullmatch(r"ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4}|\d{1,2}/\d{1,2}/\d{4}",
                    answer.lower()):
        return "date"
    if (re.fullmatch(r"(?:1\d{3}|20\d{2})", answer)
            and re.search(rf"\bnăm\s+{re.escape(answer)}\b", evidence, re.IGNORECASE)):
        return "year"
    if re.fullmatch(r"\d+(?:[.,]\d+)*(?:\s?%|\s+(?:triệu|tỷ|nghìn|km|người))", answer.lower()):
        return "number"
    return "phrase"


def _has_answer_type_cue(question, answer_type):
    text = _norm(question)
    cues = {
        "date": (r"\bngày\s+(?:nào|gì)\b", r"\bngày\s+tháng\s+nào\b",
                 r"\b(?:what|which) date\b", r"\bwhen\b", r"\bngày\s*_{2,}"),
        "year": (r"\bnăm\s+(?:nào|gì)\b", r"\b(?:what|which) year\b",
                 r"\bwhen\b", r"\bnăm\s*_{2,}"),
        "number": (r"\bbao\s+nhiêu\b", r"\bmấy\b", r"\bgiá\s+trị\s+nào\b",
                   r"\bsố\s+lượng\s+nào\b", r"\bhow\s+many\b", r"\bhow\s+much\b",
                   r"\bhow\s+long\b", r"\bwhat\s+number\b"),
    }
    return any(re.search(pattern, text) for pattern in cues.get(answer_type, ()))


def _question_matches_evidence(question, evidence, answer):
    answer_type = _answer_type(answer, evidence)
    question_terms = _content_terms(question) - _content_terms(answer)
    evidence_terms = _content_terms(evidence) - _content_terms(answer)
    overlap = question_terms & evidence_terms
    if not question_terms or not evidence_terms or not overlap:
        return False
    if answer_type in {"date", "year", "number"}:
        return (_has_answer_type_cue(question, answer_type)
                and len(overlap) >= 2
                and len(overlap) / len(question_terms) >= 0.35)
    return len(overlap) >= 1 and len(overlap) / len(question_terms) >= 0.25


def validate(item, context, seen, mode):
    """Trả về (PASS | WARNING | FAIL, lý do). Không ném lỗi với dữ liệu sai."""
    if not isinstance(item, dict):
        return "FAIL", ["dữ liệu không hợp lệ"]
    q, opts, i, ev = (item.get(k) for k in ("question", "options", "correct", "evidence"))
    if not isinstance(q, str) or not q.strip():
        return "FAIL", ["câu hỏi rỗng"]
    relevance_text = _relevance_text(q)
    if (not isinstance(opts, list) or len(opts) != 4
            or not all(isinstance(o, str) and _norm(o) for o in opts)):
        return "FAIL", ["cần đúng 4 lựa chọn không rỗng"]
    if type(i) is not int or not 0 <= i <= 3:
        return "FAIL", ["chỉ số đáp án không hợp lệ"]
    answer, others = opts[i], opts[:i] + opts[i + 1:]
    fail, warn = [], []
    if len({_norm(o) for o in opts}) != 4:
        fail.append("lựa chọn trùng nhau")
    elif any(f" {_norm(o)} " in f" {_norm(answer)} "
             or f" {_norm(answer)} " in f" {_norm(o)} " for o in others):
        fail.append("phương án sai tương đương đáp án")
    if not isinstance(ev, str) or not ev.strip() or ev not in context:
        fail.append("evidence không hợp lệ")
    elif answer not in ev:
        fail.append("đáp án không có trong evidence")
    else:
        if _asks_for_multiple_items(q):
            fail.append("câu hỏi yêu cầu nhiều đáp án")
        a = re.escape(answer)
        if any(re.search(rf"{a}\s*(,|và|hoặc|cùng)\s*{re.escape(o)}|"
                         rf"{re.escape(o)}\s*(,|và|hoặc|cùng)\s*{a}", ev) for o in others):
            fail.append("nhiều đáp án đúng (được liệt kê cùng nhau)")
        elif any(_standalone_list_occurrence(ev, o) for o in others):
            warn.append("có thể có nhiều đáp án đúng")
        if mode == "model" and not _question_matches_evidence(relevance_text, ev, answer):
            fail.append("câu hỏi không khớp evidence")
        words = set(_norm(q).split())
        for s in re.split(r"(?<=[.!?])\s+", context):
            if (s not in ev and any(o in s for o in others)
                    and len(words & set(_norm(s).split())) >= 0.6 * len(words)):
                warn.append("đoạn khác có thể ủng hộ phương án sai")
                break
    if len(q.split()) < 4:
        fail.append("câu hỏi quá ngắn")
    if mode == "model" and not q.strip().endswith("?"):
        fail.append("không có dạng câu hỏi")
    if _norm(answer) in _norm(q):
        fail.append("câu hỏi lộ đáp án")
    if any(similar(q, s) > 0.9 for s in seen):
        fail.append("trùng câu hỏi")
    long = {w for w in _norm(relevance_text).split() if len(w) > 2}
    if mode == "model" and len(long & set(_norm(context).split())) < 0.4 * len(long):
        warn.append("câu hỏi ít liên quan đến đoạn văn")
    return ("FAIL" if fail else "WARNING" if warn else "PASS"), fail + warn
