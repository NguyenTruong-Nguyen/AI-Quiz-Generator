import re
from difflib import SequenceMatcher

# PASS và WARNING được đưa vào quiz (WARNING hiển thị cho người dùng), FAIL bị loại
ALLOWED = {"PASS", "WARNING"}


def similar(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _norm(text):
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def validate(item, context, seen, mode):
    """Trả về (PASS | WARNING | FAIL, lý do). Không ném lỗi với dữ liệu sai."""
    if not isinstance(item, dict):
        return "FAIL", ["dữ liệu không hợp lệ"]
    q, opts, i, ev = (item.get(k) for k in ("question", "options", "correct", "evidence"))
    if not isinstance(q, str) or not q.strip():
        return "FAIL", ["câu hỏi rỗng"]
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
        a = re.escape(answer)
        if any(re.search(rf"{a}\s*(,|và|hoặc|cùng)\s*{re.escape(o)}|"
                         rf"{re.escape(o)}\s*(,|và|hoặc|cùng)\s*{a}", ev) for o in others):
            fail.append("nhiều đáp án đúng (được liệt kê cùng nhau)")
        elif any(o in ev for o in others):
            warn.append("có thể có nhiều đáp án đúng")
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
    long = {w for w in _norm(q).split() if len(w) > 2}
    if mode == "model" and len(long & set(_norm(context).split())) < 0.4 * len(long):
        warn.append("câu hỏi ít liên quan đến đoạn văn")
    return ("FAIL" if fail else "WARNING" if warn else "PASS"), fail + warn
