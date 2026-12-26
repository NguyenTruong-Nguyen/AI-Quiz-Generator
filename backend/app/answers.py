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


def _ends(rest):
    m = re.match(r"\s*(\w+)", rest)
    return not m or m.group(1) in STOP or m.group(1)[0].isupper()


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
        start = sentence.find(name)
        if words[0] in STARTERS:
            words, start = words[1:], start + len(words[0]) + 1
        name = " ".join(words)
        # một từ: không ở đầu câu và không phải mở đầu của từ ghép
        if len(words) >= 2 or (words and start > 0 and name not in ORG
                               and _ends(sentence[start + len(name):])):
            yield name
    try:
        from underthesea import pos_tag
    except ImportError:
        return
    for i, (word, tag) in enumerate(pos_tag(sentence)):
        if tag == "Np" and i > 0 and word not in STARTERS:
            yield word


def extract(sentence):
    found, taken = [], []
    for kind, pattern in PATTERNS:
        for m in re.finditer(pattern, sentence):
            if not any(m.group() in t for t in taken):
                found.append((m.group(), kind))
                taken.append(m.group())
    for name in _names(sentence):
        if not any(name in t for t in taken):
            found.append((name, "name"))
            taken.append(name)
    for phrase in _phrases(sentence):
        if phrase in sentence and not any(phrase in t or t in phrase for t in taken):
            found.append((phrase, "phrase"))
            taken.append(phrase)
    return found[:8]


def _phrases(sentence):
    """Cụm danh từ từ 2 từ trở lên (cần underthesea)."""
    try:
        from underthesea import chunk
    except ImportError:
        return
    words = []
    for word, pos, tag in chunk(sentence) + [("", "", "O")]:
        if tag != "I-NP":
            phrase = " ".join(words)
            if 2 <= len(phrase.split()) <= 6:
                yield phrase
            words = []
        if tag == "B-NP" or (tag == "I-NP" and words):
            if pos not in ("P", "L", "M"):
                words.append(word)
