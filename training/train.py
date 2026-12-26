"""Full fine-tuning ViT5-base. Chạy lại cùng --output sẽ tiếp tục từ checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from checks import check_args, check_rows


RESUME_ARGS = ("model", "batch", "lr", "seed", "epochs", "limit", "steps", "precision", "gradient_accumulation", "gradient_checkpointing", "source_length", "target_length")


def validate_resume_checkpoint(checkpoint, config_path, args):
    """Return prior config after rejecting an unsafe or incompatible resume."""
    if not checkpoint:
        return None
    if not config_path.exists():
        raise SystemExit("Không resume: checkpoint tồn tại nhưng thiếu train_config.json.")
    try:
        old = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SystemExit(f"Không resume: train_config.json không hợp lệ ({error}).") from error
    if not isinstance(old, dict):
        raise SystemExit("Không resume: train_config.json phải chứa JSON object.")
    changed = [key for key in RESUME_ARGS
               if old.get(key) != getattr(args, key, None)]
    if changed:
        raise SystemExit(f"Không resume: tham số đã đổi {changed}. Dùng --output khác.")
    return old


def validate_resume_data(checkpoint, old, hashes):
    if checkpoint and old.get("data_sha256") != hashes:
        raise SystemExit("Không resume: dữ liệu đã đổi. Dùng --output khác.")


def main():
    import torch
    import transformers
    from datasets import load_dataset
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                              DataCollatorForSeq2Seq, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments, set_seed)
    from transformers.trainer_utils import get_last_checkpoint

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="VietAI/vit5-base")
    p.add_argument("--output", required=True)
    p.add_argument("--data", default="data/hvu_qa/processed")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--limit", type=int, default=0, help="số mẫu để chạy thử")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--gradient-accumulation", type=int, default=8)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--source-length", type=int, default=512)
    p.add_argument("--target-length", type=int, default=64)
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp16",
                   help="fp16 với T5 dễ sinh NaN, hãy theo dõi loss")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--steps", type=int, default=200, help="chu kỳ eval và lưu")
    a = p.parse_args()
    if Path(a.output, "final").exists():
        raise SystemExit("Output đã có model 'final'. Hãy chọn --output khác.")
    if not torch.cuda.is_available() and not a.limit:
        raise SystemExit("Không có GPU. Dùng Colab GPU, hoặc --limit để chạy thử.")
    check_args(a)
    if a.gradient_accumulation <= 0 or a.source_length <= 0 or a.target_length <= 0:
        raise SystemExit("gradient accumulation and token lengths must be positive")
    if a.precision != "fp32" and not torch.cuda.is_available():
        raise SystemExit("bf16/fp16 cần GPU.")
    if a.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise SystemExit("GPU này không hỗ trợ BF16.")
    set_seed(a.seed)
    Path(a.output).mkdir(parents=True, exist_ok=True)
    last = get_last_checkpoint(a.output)
    config_path = Path(a.output, "train_config.json")
    old = validate_resume_checkpoint(last, config_path, a)
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    print(f"Thiết bị: {gpu} | resume: {last}")

    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model)
    model.config.use_cache = False
    data = load_dataset("json", data_files={
        split: f"{a.data}/{split}.jsonl" for split in ("train", "validation")})
    if a.limit:
        data = {key: value.select(range(min(a.limit, len(value))))
                for key, value in data.items()}

    from quizgen.data import build_token_limited_input

    def encode(batch):
        safe_inputs = [build_token_limited_input(c, ans, tokenizer, a.source_length,
                                                 batch["input_text"][i].startswith("answer:"))
                       for i, (c, ans) in enumerate(zip(batch["context"], batch["answer"]))]
        out = tokenizer(safe_inputs, truncation=False)
        targets = tokenizer(text_target=batch["target_text"], truncation=False)["input_ids"]
        if any(len(ids) > a.target_length for ids in targets):
            raise ValueError("target exceeds configured target length; rerun preprocessing")
        out["labels"] = targets
        return out

    for split, rows in data.items():
        check_rows(split, rows)
    hashes = {split: hashlib.sha256(Path(a.data, f"{split}.jsonl").read_bytes()).hexdigest()
              for split in ("train", "validation")}
    validate_resume_data(last, old, hashes)
    # Persist config only after checkpoint compatibility and data hashes pass.
    config_path.write_text(json.dumps({
        **vars(a), "device": gpu, "data_sha256": hashes,
        "sizes": {key: len(value) for key, value in data.items()},
        "torch": torch.__version__, "transformers": transformers.__version__}, indent=2),
        encoding="utf-8")
    data = {key: value.map(encode, batched=True, remove_columns=value.column_names)
            for key, value in data.items()}
    train_args = Seq2SeqTrainingArguments(
        output_dir=a.output, num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch, seed=a.seed, bf16=a.precision == "bf16",
        fp16=a.precision == "fp16", gradient_accumulation_steps=a.gradient_accumulation,
        per_device_eval_batch_size=a.batch, gradient_checkpointing=a.gradient_checkpointing,
        eval_strategy="steps", eval_steps=a.steps, save_steps=a.steps, logging_steps=50,
        save_total_limit=2, load_best_model_at_end=True, report_to="none")
    trainer = Seq2SeqTrainer(
        model=model, args=train_args, train_dataset=data["train"],
        eval_dataset=data["validation"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model))
    try:
        trainer.train(resume_from_checkpoint=last)
    except torch.cuda.OutOfMemoryError:
        raise SystemExit("Hết bộ nhớ GPU. Thử --batch 2 hoặc 1 (trước khi cân nhắc LoRA).")
    model.config.use_cache = True
    trainer.save_model(f"{a.output}/final")
    tokenizer.save_pretrained(f"{a.output}/final")


if __name__ == "__main__":
    main()
