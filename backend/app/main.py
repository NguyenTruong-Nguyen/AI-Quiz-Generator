import json
import logging
import time
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field, StrictInt

from .document import extract_document_with_sources, extract_text
from .essay import generate_essay, grade_essay
from .gemini_client import GeminiConfigurationError, GeminiError
from .generator import GenerationError, Generator
from .mcq_gemini import (
    MCQGeminiConfigurationError, MCQGeminiRequestError, MCQGeminiResponseError,
)
from .pipeline import RequirementNotFoundError, build_quiz

MAX_BYTES = 5 * 1024 * 1024
app = FastAPI(title="AI Quiz Generator")
logger = logging.getLogger(__name__)
generator = Generator()
quizzes = {}  # lưu trong RAM, hết hạn sau TTL giây
TTL = 3600


def load(quiz_id):
    entry = quizzes.get(quiz_id)
    if entry is None:
        raise HTTPException(404, "Không tìm thấy bài quiz. Hãy tạo lại.")
    if time.time() - entry[0] > TTL:
        quizzes.pop(quiz_id, None)
        raise HTTPException(410, "Bài quiz đã hết hạn. Hãy tạo lại.")
    return entry[1]


def public(quiz_id, quiz):
    if isinstance(quiz, dict):
        mcq = quiz["mcq"]
        essay = quiz["essay"]
        return {"id": quiz_id, "mode": generator.mode,
                "mcq_questions": [{"question": q["question"], "options": q["options"],
                                   "warnings": q["warnings"],
                                   "selected_answer_index": state["selected_answer_index"],
                                   "is_correct": state["is_correct"]}
                                  for q, state in zip(mcq, quiz["mcq_answers"])],
                "essay_questions": [{"question_id": q["id"],
                                     "question": q["data"]["question"]} for q in essay],
                "counts": {"mcq": len(mcq), "essay": len(essay)},
                "mcq_generation": quiz.get("mcq_generation", {
                    "requested": len(mcq), "generated": len(mcq), "missing": 0,
                    "timed_out": False,
                })}
    response = {"id": quiz_id, "mode": generator.mode, "questions": [
        {"question": q["question"], "options": q["options"],
         "warnings": q["warnings"]} for q in quiz]}
    if hasattr(quiz, "timed_out"):
        response["mcq_generation"] = {
            "requested": quiz.requested, "generated": quiz.generated,
            "missing": quiz.missing, "timed_out": quiz.timed_out,
        }
    return response


def _mcq_service_http_error(error):
    logger.warning(
        "MCQ Gemini pipeline failed: exception_class=%s category=%s stage=%s "
        "origin=%s batch_size=%s candidate_count=%s candidate_index=%s candidate_id=%s",
        type(error).__name__,
        getattr(error, "category", "unclassified"),
        getattr(error, "stage", "unknown"),
        getattr(error, "origin", "unknown"),
        getattr(error, "batch_size", None),
        getattr(error, "candidate_count", None),
        getattr(error, "candidate_index", None),
        getattr(error, "candidate_id", None),
    )
    if isinstance(error, MCQGeminiConfigurationError):
        return HTTPException(503, "Dịch vụ tạo câu hỏi trắc nghiệm chưa được cấu hình.")
    if isinstance(error, MCQGeminiResponseError):
        return HTTPException(502, "Dịch vụ tạo câu hỏi trắc nghiệm trả về phản hồi không hợp lệ.")
    return HTTPException(502, "Không thể tạo câu hỏi trắc nghiệm do dịch vụ xử lý đang gặp sự cố.")


@app.get("/health")
def health():
    return {"status": "ok", "mode": generator.mode}


@app.get("/quiz/{quiz_id}")
def get_quiz(quiz_id: str):
    return public(quiz_id, load(quiz_id))


class Submission(BaseModel):
    answers: list[int | None]


class QuestionAnswer(BaseModel):
    question_index: StrictInt = Field(ge=0)
    selected_answer_index: StrictInt = Field(ge=0)


class EssayAnswer(BaseModel):
    answer: str = Field(max_length=12000)


@app.post("/quiz")
def create_quiz(file: UploadFile = File(...), limit: int = Query(5, ge=1, le=20)):
    try:
        data = file.file.read(MAX_BYTES + 1)
    except Exception:
        raise HTTPException(400, "Không thể đọc file tải lên.") from None
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File lớn hơn 5 MB.")
    try:
        text = extract_text(file.filename, data)
    except Exception:
        raise HTTPException(400, "Không thể đọc tài liệu. Hãy kiểm tra file PDF hoặc TXT.") from None
    if not isinstance(text, str):
        raise HTTPException(400, "Không thể đọc tài liệu. Hãy kiểm tra file PDF hoặc TXT.")
    if len(text.split()) < 20:
        raise HTTPException(422, "Tài liệu quá ngắn hoặc là PDF scan (chưa hỗ trợ OCR).")
    try:
        quiz = build_quiz(text, generator, limit)
    except (MCQGeminiConfigurationError, MCQGeminiResponseError,
            MCQGeminiRequestError) as error:
        raise _mcq_service_http_error(error) from None
    except GenerationError:
        raise HTTPException(500, "Không thể sinh câu hỏi từ tài liệu. Vui lòng thử lại.") from None
    except Exception:
        raise HTTPException(500, "Đã xảy ra lỗi khi tạo quiz. Vui lòng thử lại.") from None
    if not quiz and not bool(getattr(quiz, "timed_out", False)):
        raise HTTPException(422, "Không tạo được câu hỏi trắc nghiệm hợp lệ từ tài liệu.")
    quiz_id = uuid.uuid4().hex
    quizzes[quiz_id] = (time.time(), quiz)
    return public(quiz_id, quiz)


@app.post("/quiz/generate")
def generate_unified_quiz(file: UploadFile = File(...),
                          mcq_count: int = Form(0, ge=0, le=20),
                          essay_count: int = Form(0, ge=0, le=10),
                          requirements: str | None = Form(None, max_length=2000)):
    if mcq_count == 0 and essay_count == 0:
        raise HTTPException(422, "Cần tạo ít nhất một câu hỏi trắc nghiệm hoặc tự luận.")
    try:
        data = file.file.read(MAX_BYTES + 1)
    except Exception:
        raise HTTPException(400, "Không thể đọc tệp tải lên.") from None
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Tệp vượt quá giới hạn 5 MB.")
    try:
        extracted = extract_document_with_sources(file.filename, data)
    except Exception:
        raise HTTPException(400, "Không thể đọc tài liệu PDF hoặc TXT đã tải lên.") from None
    text = extracted.get("text") if isinstance(extracted, dict) else None
    sources = extracted.get("sources") if isinstance(extracted, dict) else None
    if not isinstance(text, str):
        raise HTTPException(400, "Không thể đọc tài liệu PDF hoặc TXT đã tải lên.")
    if len(text.split()) < 20 or len(text.strip()) < 30:
        raise HTTPException(422, "Tài liệu quá ngắn hoặc không có văn bản đọc được.")
    mcq, essays = [], []
    mcq_generation = {"requested": mcq_count, "generated": 0,
                      "missing": mcq_count, "timed_out": False}
    try:
        if mcq_count:
            mcq = build_quiz(text, generator, mcq_count, requirements=requirements)
            mcq_generation = {
                "requested": mcq_count,
                "generated": len(mcq),
                "missing": max(0, mcq_count - len(mcq)),
                "timed_out": bool(getattr(mcq, "timed_out", False)),
            }
        if essay_count:
            essays = generate_essay(text, essay_count, sources=sources,
                                    source_filename=file.filename, requirements=requirements)
            essays = essays["questions"]
    except (MCQGeminiConfigurationError, MCQGeminiResponseError,
            MCQGeminiRequestError) as error:
        raise _mcq_service_http_error(error) from None
    except RequirementNotFoundError as error:
        raise HTTPException(422, str(error)) from None
    except GeminiConfigurationError:
        raise HTTPException(503, "Dịch vụ tạo câu hỏi tự luận chưa được cấu hình.") from None
    except GeminiError as error:
        logger.error(
        "Unified quiz essay generation failed: exception_class=%s reason=%s",
        type(error).__name__,
        str(error),
    )
        raise HTTPException(502, "Không thể tạo câu hỏi tự luận. Vui lòng thử lại.") from None
    except GenerationError:
        raise HTTPException(500, "Không thể sinh câu hỏi trắc nghiệm từ tài liệu.") from None
    except ValueError:
        raise HTTPException(422, "Yêu cầu tạo câu hỏi không hợp lệ.") from None
    except Exception:
        raise HTTPException(500, "Đã xảy ra lỗi khi tạo quiz. Vui lòng thử lại.") from None
    if mcq_count and not mcq and not mcq_generation["timed_out"]:
        raise HTTPException(422, "Không tạo được câu hỏi trắc nghiệm hợp lệ từ tài liệu.")
    if len(mcq) + len(essays) == 0 and not mcq_generation["timed_out"]:
        raise HTTPException(422, "Không tạo được câu hỏi từ tài liệu.")
    quiz_id = uuid.uuid4().hex
    quiz = {"mcq": mcq,
            "mcq_answers": [{"selected_answer_index": None, "is_correct": None}
                            for _ in mcq],
            "essay": [{"id": uuid.uuid4().hex, "data": question}
                      for question in essays],
            "mcq_generation": mcq_generation,
            "document": text, "sources": sources,
            "source_filename": file.filename}
    quizzes[quiz_id] = (time.time(), quiz)
    return public(quiz_id, quiz)


@app.post("/quiz/{quiz_id}/answer")
def answer_question(quiz_id: str, submission: QuestionAnswer):
    quiz = load(quiz_id)
    if not isinstance(quiz, dict):
        raise HTTPException(422, "Quiz này không hỗ trợ gửi từng câu trả lời.")
    question_index = submission.question_index
    selected_answer_index = submission.selected_answer_index
    if isinstance(question_index, bool) or not 0 <= question_index < len(quiz["mcq"]):
        raise HTTPException(422, "Chỉ số câu hỏi không hợp lệ.")
    question = quiz["mcq"][question_index]
    if isinstance(selected_answer_index, bool) or not 0 <= selected_answer_index < len(question["options"]):
        raise HTTPException(422, "Chỉ số đáp án không hợp lệ.")
    correct = question["correct"]
    is_correct = selected_answer_index == correct
    quiz["mcq_answers"][question_index] = {
        "selected_answer_index": selected_answer_index,
        "is_correct": is_correct,
    }
    return {"is_correct": is_correct,
            "correct_answer": question["options"][correct],
            "correct_answer_index": correct,
            "explanation": None,
            "source_evidence": question.get("evidence")}


@app.post("/quiz/{quiz_id}/essay/{question_id}/grade")
def grade_unified_essay(quiz_id: str, question_id: str, submission: EssayAnswer):
    quiz = load(quiz_id)
    if not isinstance(quiz, dict):
        raise HTTPException(422, "Quiz này không có câu hỏi tự luận.")
    question = next((item for item in quiz["essay"] if item["id"] == question_id), None)
    if question is None:
        raise HTTPException(404, "Không tìm thấy câu hỏi tự luận.")
    data = question["data"]
    try:
        return grade_essay(
            data["question"], submission.answer, data["reference_answer"],
            data["key_points"], quiz["document"], sources=quiz["sources"],
            source_filename=quiz["source_filename"])
    except ValueError:
        raise HTTPException(422, "Câu trả lời tự luận không hợp lệ.") from None
    except GeminiConfigurationError:
        raise HTTPException(503, "Dịch vụ chấm câu hỏi tự luận chưa được cấu hình.") from None
    except GeminiError:
        raise HTTPException(502, "Không thể chấm câu trả lời tự luận. Vui lòng thử lại.") from None
    except Exception:
        raise HTTPException(500, "Đã xảy ra lỗi khi chấm câu trả lời tự luận.") from None


@app.post("/quiz/{quiz_id}/grade")
def grade(quiz_id: str, submission: Submission):
    quiz = load(quiz_id)
    if isinstance(quiz, dict):
        raise HTTPException(422, "Quiz kết hợp sử dụng endpoint trả lời từng câu hỏi.")
    if any(a is not None and not 0 <= a <= 3 for a in submission.answers):
        raise HTTPException(422, "Đáp án phải từ 0 đến 3.")
    if len(submission.answers) != len(quiz):
        raise HTTPException(400, "Số câu trả lời không khớp.")
    results = [{"is_correct": a == q["correct"], "correct": q["correct"],
                "evidence": q["evidence"], "explanation": None}
               for a, q in zip(submission.answers, quiz)]
    return {"score": sum(r["is_correct"] for r in results),
            "total": len(quiz), "results": results}


@app.post("/essay/generate")
def create_essay(file: UploadFile = File(...), count: int = Query(5, ge=1, le=10),
                 difficulty: str = Query("medium", pattern="^(easy|medium|hard)$")):
    try:
        data = file.file.read(MAX_BYTES + 1)
    except Exception:
        raise HTTPException(400, "Could not read the uploaded file.") from None
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File lớn hơn 5 MB.")
    try:
        extracted = extract_document_with_sources(file.filename, data)
    except Exception:
        raise HTTPException(400, "Could not read the uploaded PDF or TXT file.") from None
    if not isinstance(extracted, dict) or not isinstance(extracted.get("text"), str):
        raise HTTPException(400, "Could not read the uploaded PDF or TXT file.")
    if len(extracted["text"].strip()) < 30:
        raise HTTPException(422, "Tài liệu quá ngắn hoặc không có văn bản đọc được.")
    try:
        return generate_essay(extracted["text"], count, difficulty,
                              sources=extracted["sources"], source_filename=file.filename)
    except ValueError:
        raise HTTPException(422, "Essay generation input is invalid.") from None
    except GeminiConfigurationError as error:
        raise HTTPException(503, str(error)) from None
    except GeminiError as error:
        raise HTTPException(502, str(error)) from None
    except Exception:
        raise HTTPException(500, "Essay generation failed.") from None


@app.post("/essay/grade")
def grade_essay_answer(file: UploadFile = File(...), question: str = Form(...),
                       answer: str = Form(""), reference_answer: str = Form(...),
                       key_points: str = Form(...)):
    try:
        data = file.file.read(MAX_BYTES + 1)
    except Exception:
        raise HTTPException(400, "Could not read the uploaded file.") from None
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File exceeds the 5 MB limit.")
    try:
        extracted = extract_document_with_sources(file.filename, data)
    except Exception:
        raise HTTPException(400, "Could not read the uploaded PDF or TXT file.") from None
    if not isinstance(extracted, dict) or not isinstance(extracted.get("text"), str):
        raise HTTPException(400, "Could not read the uploaded PDF or TXT file.")
    try:
        parsed_key_points = json.loads(key_points)
    except (TypeError, json.JSONDecodeError):
        raise HTTPException(422, "Essay grading input is invalid.") from None
    try:
        return grade_essay(question, answer, reference_answer, parsed_key_points,
                           extracted["text"], sources=extracted.get("sources"),
                           source_filename=file.filename)
    except ValueError:
        raise HTTPException(422, "Essay grading input is invalid.") from None
    except GeminiConfigurationError as error:
        raise HTTPException(503, str(error)) from None
    except GeminiError as error:
        raise HTTPException(502, str(error)) from None
    except Exception:
        raise HTTPException(500, "Essay grading failed.") from None
