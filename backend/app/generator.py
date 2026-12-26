import logging
import os

from quizgen.data import build_token_limited_input

log = logging.getLogger(__name__)


class GenerationError(RuntimeError):
    pass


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
                out = self.model.generate(**inputs, max_new_tokens=64, num_beams=4)
            text = self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        except Exception as error:
            raise GenerationError(f"Mô hình sinh câu hỏi bị lỗi: {error}") from error
        if not text:
            log.warning("Mô hình sinh chuỗi rỗng, bỏ qua đáp án %r", answer)
        return text
