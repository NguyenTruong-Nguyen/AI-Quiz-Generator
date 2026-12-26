NAMES = ("bleu", "rouge", "meteor", "bertscore")


def prepare(name, preds, golds):
    """Prepare inputs for evaluate's metric schemas (golds is list[list[str]])."""
    if name not in NAMES:
        raise ValueError(f"unknown metric: {name}")
    if not preds or len(preds) != len(golds):
        raise ValueError("predictions và references phải cùng độ dài, khác rỗng")
    if any(not isinstance(p, str) for p in preds) or any(
            not isinstance(g, list) or not g
            or not all(isinstance(r, str) and r.strip() for r in g) for g in golds):
        raise ValueError("references phải là list chuỗi không rỗng cho mỗi mẫu")
    # evaluate BLEU accepts multiple refs per prediction. ROUGE, METEOR, and
    # BERTScore take one string reference per prediction; choose the first
    # reference consistently for those metrics.
    refs = golds if name == "bleu" else [group[0] for group in golds]
    kwargs = {"predictions": preds, "references": refs}
    if name == "bertscore":
        kwargs["lang"] = "vi"
    return kwargs


def compute(names, preds, golds, load):
    scores, errors = {}, {}
    for name in names:
        try:
            out = load(name).compute(**prepare(name, preds, golds))
            if name == "bertscore":
                scores["bertscore_f1"] = sum(out["f1"]) / len(out["f1"])
            else:
                key = "rougeL" if name == "rouge" else name
                scores[key] = float(out[key])
        except Exception as error:
            errors[name] = f"{type(error).__name__}: {error}"
    return scores, errors
