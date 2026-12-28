import logging
import os

from quizgen.data import build_token_limited_input

log = logging.getLogger(__name__)


class GenerationError(RuntimeError):
    pass


def fast_mode_enabled():
    """Fast mode is enabled by default; an explicit zero keeps legacy generation."""
    value = os.getenv("MCQ_FAST_MODE")
    return value is None or value.strip() != "0"


class Generator:
    """Không có MODEL_DIR: demo. Có MODEL_DIR mà lỗi: dừng, không chuyển sang demo."""

    def __init__(self, model_dir=None, device=None):
        self.model = None
        self.answer_first = os.getenv("ANSWER_FIRST") == "1"
        self.source_length = int(os.getenv("SOURCE_LENGTH", "512"))
        model_dir = model_dir or os.getenv("MODEL_DIR")
        if not model_dir:
            return
        if not os.path.isfile(os.path.join(model_dir, "config.json")):
            raise RuntimeError(f"MODEL_DIR không phải checkpoint hợp lệ: {model_dir}")
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        device = device or os.getenv("DEVICE", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("DEVICE=cuda nhưng không có GPU khả dụng.")
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device).eval()

    @property
    def mode(self):
        return "model" if self.model else "demo"

    def _prepare_inputs(self, context, answer):
        text = build_token_limited_input(context, answer, self.tokenizer,
                                         self.source_length, self.answer_first)
        return self.tokenizer(text, return_tensors="pt", truncation=False,
                              return_token_type_ids=False).to(self.device)

    def question(self, context, sentence, answer):
        if not self.model:
            return "Điền vào chỗ trống: " + sentence.replace(answer, "_____")
        import torch
        try:
            inputs = self._prepare_inputs(context, answer)
            with torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=64,
                                          num_beams=2 if fast_mode_enabled() else 4)
            text = self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        except Exception as error:
            raise GenerationError(f"Mô hình sinh câu hỏi bị lỗi: {error}") from error
        if not text:
            log.warning("Question generation returned empty output")
        return text

    def questions(self, candidates, fast_mode=True):
        """Generate aligned questions for ``(context, sentence, answer)`` rows."""
        candidates = list(candidates)
        if not candidates:
            return []
        if not self.model:
            return ["Điền vào chỗ trống: " + sentence.replace(answer, "_____")
                    for _context, sentence, answer in candidates]

        import torch
        results = [None] * len(candidates)
        try:
            texts = [build_token_limited_input(context, answer, self.tokenizer,
                                               self.source_length, self.answer_first)
                     for context, _sentence, answer in candidates]
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True,
                                    truncation=False, return_token_type_ids=False).to(self.device)
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs, max_new_tokens=64, num_beams=2 if fast_mode else 4)
            if len(outputs) != len(candidates):
                raise ValueError("model returned a different batch size")
            for index, output in enumerate(outputs):
                try:
                    results[index] = self.tokenizer.decode(
                        output, skip_special_tokens=True).strip()
                except Exception as error:
                    results[index] = GenerationError(
                        f"Question decode failed: {type(error).__name__}")
            return results
        except Exception:
            # A batch-level failure may still be recoverable when rows are retried alone.
            for index, (context, sentence, answer) in enumerate(candidates):
                try:
                    results[index] = self.question(context, sentence, answer)
                except Exception as error:
                    results[index] = error
            return results
