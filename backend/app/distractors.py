import random

from .validator import similar


def make(answer, kind, pool):
    """3 phương án sai cùng loại, ưu tiên lấy từ tài liệu."""
    low = answer.lower()
    options = []
    for text, k in pool:
        t = text.lower()
        if k == kind and t not in low and low not in t and text not in options \
                and (k in ("year", "number", "date") or all(
                    similar(text, o) < 0.85 for o in options + [answer])):
            options.append(text)
    # không tự bịa: thiếu phương án thì bỏ câu hỏi
    return random.sample(options, 3) if len(options) >= 3 else None
