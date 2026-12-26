import json
import time
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from .document import extract_document_with_sources, extract_text
from .essay import generate_essay, grade_essay
from .gemini_client import GeminiConfigurationError, GeminiError
from .generator import GenerationError, Generator
from .pipeline import build_quiz

MAX_BYTES = 5 * 1024 * 1024
app = FastAPI(title="AI Quiz Generator")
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
    return {"id": quiz_id, "mode": generator.mode, "questions": [
        {"question": q["question"], "options": q["options"],
         "warnings": q["warnings"]} for q in quiz]}


@app.get("/health")
def health():
    return {"status": "ok", "mode": generator.mode}


@app.get("/quiz/{quiz_id}")
def get_quiz(quiz_id: str):
    return public(quiz_id, load(quiz_id))


class Submission(BaseModel):
    answers: list[int | None]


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
    except GenerationError:
        raise HTTPException(500, "Không thể sinh câu hỏi từ tài liệu. Vui lòng thử lại.") from None
    except Exception:
        raise HTTPException(500, "Đã xảy ra lỗi khi tạo quiz. Vui lòng thử lại.") from None
    if not quiz:
        raise HTTPException(422, "Không tạo được câu hỏi. Hãy dùng tài liệu có "
                                 "chữ chọn được, chứa tên riêng, năm hoặc số liệu.")
    quiz_id = uuid.uuid4().hex
    quizzes[quiz_id] = (time.time(), quiz)
    return public(quiz_id, quiz)


@app.post("/quiz/{quiz_id}/grade")
def grade(quiz_id: str, submission: Submission):
    quiz = load(quiz_id)
    if any(a is not None and not 0 <= a <= 3 for a in submission.answers):
        raise HTTPException(422, "Đáp án phải từ 0 đến 3.")
    if len(submission.answers) != len(quiz):
        raise HTTPException(400, "Số câu trả lời không khớp.")
    results = [{"is_correct": a == q["correct"], "correct": q["correct"],
                "evidence": q["evidence"],
                "explanation": f"Tài liệu nêu đáp án là “{q['options'][q['correct']]}”."} for a, q in zip(submission.answers, quiz)]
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
