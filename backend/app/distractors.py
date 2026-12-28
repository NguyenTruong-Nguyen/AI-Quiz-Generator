import re
import random

from . import answers
from .validator import similar


_ORG_PREFIXES = (
    "đại học", "trường", "viện", "học viện", "công ty", "bộ", "ngân hàng",
)
_PLACE_PREFIXES = (
    "thành phố", "tỉnh", "quốc gia", "nước", "huyện", "thị xã", "thị trấn", "đảo",
)
_PERSON_PREFIXES = (
    "ông", "bà", "cô", "thầy", "tiến sĩ", "giáo sư", "gs", "ts", "dr",
)
_PERSON_SURNAMES = {
    "nguyễn", "trần", "lê", "phạm", "hoàng", "huỳnh", "phan", "vũ", "võ",
    "đặng", "bùi", "đỗ", "hồ", "ngô", "dương", "lý", "đinh", "trịnh", "tạ",
}
_GENERIC_NAME_LABELS = {
    "đơn vị", "lĩnh vực", "nhân lực", "trung tâm", "thành viên", "tổ chức",
}
_DEMONSTRATIVES = {"này", "đó", "ấy", "kia"}
_ACADEMIC_FIELDS = {
    "khoa học tự nhiên", "khoa học xã hội", "công nghệ", "kinh tế",
}


def _normalized(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE))


def _category(text, kind):
    """Classify only answer categories supported by the candidate's form."""
    if not isinstance(text, str) or not text.strip():
        return None
    normalized = _normalized(text)
    words = normalized.split()
    if not words:
        return None
    if kind == "date":
        date_text = " ".join(text.casefold().split())
        if re.fullmatch(
                r"ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4}|\d{1,2}/\d{1,2}/\d{4}",
                date_text):
            return "date"
        return None
    if kind == "year":
        return "year" if re.fullmatch(r"(?:1\d{3}|20\d{2})", normalized) else None
    if kind == "number":
        match = re.fullmatch(
            r"\d+(?:[.,]\d+)*(?:\s*(%|triệu|tỷ|nghìn|km|người))?",
            " ".join(text.casefold().split()))
        if not match:
            return None
        unit = match.group(1) or "scalar"
        return f"number:{unit}"
    if kind == "phrase":
        if not answers._is_standalone_phrase(text):
            return None
        if normalized in _ACADEMIC_FIELDS:
            return "phrase:academic_field"
        return "phrase:short" if len(words) <= 4 else "phrase:long"
    if kind != "name":
        return None

    if words[-1] in _DEMONSTRATIVES or normalized in _GENERIC_NAME_LABELS:
        return None
    if any(normalized.startswith(prefix + " ") for prefix in _PLACE_PREFIXES):
        return "place"
    if any(normalized.startswith(prefix + " ") for prefix in _ORG_PREFIXES):
        return "org"
    if normalized.startswith("trung tâm ") and len(words) >= 4:
        return "org"
    if any(normalized.startswith(prefix + " ") for prefix in _PERSON_PREFIXES):
        return "person"
    if len(words) in (3, 4) and words[0] in _PERSON_SURNAMES:
        return "person"
    return None


def make(answer, kind, pool):
    """3 phương án sai cùng loại, ưu tiên lấy từ tài liệu."""
    if not isinstance(answer, str) or not answer.strip() or kind not in {
        "date", "year", "number", "name", "phrase",
    }:
        return None
    normalized_answer = _normalized(answer)
    answer_category = _category(answer, kind)
    if answer_category is None:
        return None
    if kind == "phrase" and not answers._is_standalone_phrase(answer):
        return None
    options = []
    seen = set()
    for candidate in pool:
        if not isinstance(candidate, (tuple, list)) or len(candidate) != 2:
            continue
        text, candidate_kind = candidate
        if not isinstance(text, str) or not text.strip() or candidate_kind != kind:
            continue
        normalized = _normalized(text)
        if normalized == normalized_answer or normalized in seen:
            continue
        if _category(text, candidate_kind) != answer_category:
            continue
        if kind == "phrase" and not answers._is_standalone_phrase(text):
            continue
        # Token containment is a conservative lexical duplicate filter.
        if kind in ("name", "phrase") and (
                f" {normalized} " in f" {normalized_answer} "
                or f" {normalized_answer} " in f" {normalized} "):
            continue
        # String similarity is only a phrase near-duplicate heuristic, not a semantic test.
        if kind == "phrase" and any(
                similar(text, other) >= 0.85 for other in options + [answer]):
            continue
        options.append(text.strip())
        seen.add(normalized)
    # không tự bịa: thiếu phương án thì bỏ câu hỏi
    return random.sample(options, 3) if len(options) >= 3 else None
