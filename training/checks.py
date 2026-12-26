def check_args(a):
    for name in ("batch", "epochs", "steps", "lr"):
        if getattr(a, name) <= 0:
            raise ValueError(f"--{name} phải lớn hơn 0")
    if a.limit < 0:
        raise ValueError("--limit không được âm")


def check_rows(name, rows):
    if len(rows) == 0:
        raise ValueError(f"tập {name} rỗng")
    for i, row in enumerate(rows):
        for key in ("input_text", "target_text"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{name}, dòng {i}: thiếu {key}")
