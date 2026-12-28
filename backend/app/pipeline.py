# -*- coding: utf-8 -*-
import logging
import random
import re
import time
from collections import Counter

from . import answers, document
from .generator import fast_mode_enabled
from .mcq_gemini import MCQGeminiResponseError, MCQGeminiService
from .validator import ALLOWED, validate

log = logging.getLogger(__name__)


class RequirementNotFoundError(ValueError):
    """The requested focus could not be matched to the uploaded source."""


_REQUIREMENT_STOP_WORDS = {
    # English control words and generic quiz/document terms.
    "a", "an", "and", "about", "based", "by", "chapter", "create", "focus", "for",
    "from", "in", "into", "make", "of", "on", "or", "question", "questions", "section",
    "the", "this", "to", "topic", "with", "part", "content", "document", "please",
    "claim", "assert", "say", "must", "should", "include", "use",
    # Vietnamese control words and generic quiz/document terms.
    "và", "cho", "các", "câu", "hỏi", "liên", "quan", "nội", "dung", "phần",
    "tập", "trung", "tạo", "về", "trong", "từ", "chương", "tài", "liệu",
    "hãy", "khẳng", "định", "đã", "đạt",
}


def _terms(value):
    return {word for word in re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE)
            if word not in _REQUIREMENT_STOP_WORDS and (len(word) > 1 or word.isdigit())}


_SECTION_MARKER = re.compile(
    r"(?i)\b(?:chapter|chap\.?|section|part)\s*(\d+)\b|(?:chương|phần)\s*(\d+)\b")
_SECTION_HEADING = re.compile(
    r"(?i)^\s*(?:chapter|chap\.?|section|part)\s*(\d+)"
    r"(?:\s*[:.\-–—]\s*[^.!?]+)?\s*[.!?]?\s*$"
    r"|^\s*(?:chương|phần)\s*(\d+)"
    r"(?:\s*[:.\-–—]\s*[^.!?]+)?\s*[.!?]?\s*$")


def _section_numbers(value):
    return {next(number for number in match.groups() if number is not None)
            for match in _SECTION_MARKER.finditer(value)}


def _section_heading_number(sentence):
    match = _SECTION_HEADING.fullmatch(sentence)
    if match is None:
        return None
    return next(number for number in match.groups() if number is not None)


def _requirement_filter(requirements, chunks):
    requested_terms = _terms(requirements)
    target_sections = _section_numbers(requirements)
    requested_content_terms = requested_terms - target_sections
    source_terms = _terms(" ".join(chunks))
    matched_content_terms = requested_content_terms & source_terms

    if target_sections:
        source_sections = {
            section for chunk in chunks for sentence in document.sentences(chunk)
            if (section := _section_heading_number(sentence)) is not None
        }
        if not target_sections.issubset(source_sections):
            raise RequirementNotFoundError(
                "Không tìm thấy chương hoặc phần được yêu cầu trong tài liệu.")

    if requested_content_terms:
        # Partial keyword requests are accepted only when at least half of the
        # distinct content terms occur in the document. Missing terms are never
        # treated as facts or used to broaden the match.
        minimum_matches = (len(requested_content_terms) + 1) // 2
        if len(matched_content_terms) < minimum_matches:
            raise RequirementNotFoundError(
                "Không tìm thấy đủ từ khóa chủ đề trong tài liệu để lọc câu hỏi.")
    elif not target_sections:
        raise RequirementNotFoundError(
            "Yêu cầu chưa nêu chủ đề hoặc số chương/phần có thể đối chiếu với tài liệu.")

    minimum_matches = (len(requested_content_terms) + 1) // 2
    return target_sections, matched_content_terms, minimum_matches


_MULTIPLE_ANSWER_WARNING = "có thể có nhiều đáp án đúng"
_GEMINI_BATCH_SIZE = 5
_MCQ_TIMEOUT_SECONDS = 240
_ANSWER_KINDS = {"date", "year", "number", "name", "phrase"}
_GEMINI_CRITERIA = (
    ("question_grounded", "question_grounded"),
    ("distractors_compatible", "distractors_compatible"),
    ("single_correct_answer", "single_correct_answer"),
)


def _group_chunk_sentences(sentences, size=1200):
    """Mirror document.chunk boundaries while preserving extracted line boundaries."""
    groups, current = [], []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence])) > size:
            groups.append(current)
            current = current[-1:]
        current.append(sentence)
    if current:
        groups.append(current)
    return groups


def _validate_batch_mapping(generated, batch):
    context = {"stage": "pipeline_mapping", "origin": "local_validation",
               "category": "response_mapping", "batch_size": len(batch),
               "candidate_count": len(batch)}
    if not isinstance(generated, dict):
        raise MCQGeminiResponseError("MCQ batch mapping is invalid.", **context)
    expected_ids = {candidate["candidate_id"] for candidate in batch}
    if set(generated) != expected_ids:
        raise MCQGeminiResponseError("MCQ batch candidate IDs do not match the request.", **context)
    for candidate_id in expected_ids:
        result = generated[candidate_id]
        if getattr(result, "candidate_id", None) != candidate_id:
            raise MCQGeminiResponseError(
                "MCQ result is mapped to the wrong candidate ID.",
                candidate_id=candidate_id, **context)
    return generated


class MCQQuizResult(list):
    """List-compatible MCQ result with safe generation progress metadata."""

    def __init__(self, values=(), *, requested=0, timed_out=False, fast_mode=True):
        super().__init__(values)
        self.requested = requested
        self.generated = len(self)
        self.missing = max(0, requested - len(self))
        self.timed_out = timed_out
        self.fast_mode = fast_mode


def _definition_question(sentence, answer):
    term, separator, definition = sentence.partition(":")
    if (not separator or not definition.strip()
            or term.strip().casefold() != answer.strip().casefold()
            or not answers.is_definition_term(sentence, answer)):
        return None
    return f"Thuật ngữ nào được định nghĩa là «{definition.strip()}»?"


def build_quiz(text, generator, limit=5, requirements=None, mcq_service=None):
    if limit <= 0:
        return MCQQuizResult(requested=limit)
    fast_mode = fast_mode_enabled()
    started = time.monotonic()
    all_items = []
    cleaned_text = document.clean(text)
    chunks = document.chunk(cleaned_text)
    sentence_groups = _group_chunk_sentences(document.sentences(cleaned_text))
    target_sections = None
    focus_terms = None
    minimum_matches = 0
    if requirements and requirements.strip():
        target_sections, focus_terms, minimum_matches = _requirement_filter(requirements, chunks)
    active_section = None
    section_terms = {}
    section_sentences = {}
    seen_section_sentences = {}
    for context, context_sentences in zip(chunks, sentence_groups):
        for sentence in context_sentences:
            heading_number = _section_heading_number(sentence)
            if heading_number is not None:
                active_section = heading_number
            section_terms.setdefault(active_section, set()).update(_terms(sentence))
            if active_section is not None:
                seen = seen_section_sentences.setdefault(active_section, set())
                if sentence not in seen:
                    section_sentences.setdefault(active_section, []).append(sentence)
                    seen.add(sentence)
            if heading_number is not None or not answers.is_candidate_sentence(sentence):
                continue
            all_items += [(context, sentence, answer, kind, active_section)
                          for answer, kind in answers.extract(sentence)]
    if requirements is None or not requirements.strip():
        items = all_items
    elif target_sections:
        if focus_terms:
            for section in target_sections:
                if len(section_terms.get(section, set()) & focus_terms) < minimum_matches:
                    raise RequirementNotFoundError(
                        "Không tìm thấy đủ từ khóa chủ đề trong chương/phần được yêu cầu.")
        items = [item for item in all_items
                 if item[4] in target_sections]
    elif focus_terms:
        available_sections = {section for section in section_terms if section is not None}
        if available_sections:
            matching_sections = {
                section for section in available_sections
                if len(section_terms[section] & focus_terms) >= minimum_matches
            }
            if not matching_sections:
                raise RequirementNotFoundError(
                    "Không tìm thấy chủ đề yêu cầu trong phần nào của tài liệu.")
            items = [item for item in all_items if item[4] in matching_sections]
        else:
            items = [item for item in all_items
                     if len(_terms(item[0]) & focus_terms) >= minimum_matches]
    else:
        items = all_items
    if requirements and requirements.strip() and not items:
        raise RequirementNotFoundError(
            "Không tìm thấy câu hỏi phù hợp với chủ đề hoặc chương/phần yêu cầu trong tài liệu.")
    if requirements and requirements.strip() and any(item[4] is not None for item in items):
        items = [(" ".join(section_sentences[item[4]]), *item[1:]) for item in items]
    rank = {"date": 0, "year": 1, "number": 2, "name": 3, "phrase": 4}
    # IDs follow the stable source/extraction order. Candidate processing may
    # still be shuffled to preserve the existing question selection behavior.
    items = [(f"mcq-{index:06d}", *item) for index, item in enumerate(items)]
    random.shuffle(items)
    items.sort(key=lambda x: (not answers.is_definition_term(x[2], x[3]), rank[x[4]]))
    quiz, used_answers, used_sentences = [], set(), set()
    template_count = 0
    vit5_question_count = 0
    batch_sizes = []
    timed_out = False
    rejected_count = 0
    rejection_counts = Counter()
    batches_sent = 0
    candidates_examined = 0
    question_calls = 0
    questions_prepared = 0
    empty_questions = 0
    duplicate_candidates_skipped = 0
    candidates = iter(items)

    while len(quiz) < limit:
        if (fast_mode and candidates_examined < len(items)
                and time.monotonic() - started >= _MCQ_TIMEOUT_SECONDS):
            timed_out = True
            break
        batch_index = batches_sent + 1
        batch_limit = min(_GEMINI_BATCH_SIZE, limit - len(quiz))
        batch_records = []
        vit5_jobs = []
        question_generation_ms = 0.0
        while len(batch_records) < batch_limit:
            try:
                candidate_id, context, sentence, answer, kind, _section = next(candidates)
            except StopIteration:
                break
            candidates_examined += 1
            if answer in used_answers or sentence in used_sentences:
                duplicate_candidates_skipped += 1
                continue

            question = _definition_question(sentence, answer) if fast_mode else None
            record = {
                "candidate_id": candidate_id,
                "context": context,
                "evidence": sentence,
                "correct_answer": answer,
                "answer_kind": kind,
            }
            if question is not None:
                template_count += 1
                record["question"] = question
            else:
                vit5_jobs.append((len(batch_records), (sentence if fast_mode else context,
                                                        sentence, answer)))
            batch_records.append(record)

        if vit5_jobs:
            question_started = time.perf_counter()
            if fast_mode and callable(getattr(generator, "questions", None)):
                try:
                    outputs = generator.questions([job for _index, job in vit5_jobs], fast_mode=True)
                except Exception:
                    outputs = []
                if not isinstance(outputs, (list, tuple)) or len(outputs) != len(vit5_jobs):
                    outputs = [None] * len(vit5_jobs)
                    for output_index, (_record_index, (context, sentence, answer)) in enumerate(vit5_jobs):
                        try:
                            outputs[output_index] = generator.question(context, sentence, answer)
                        except Exception as error:
                            outputs[output_index] = error
            else:
                outputs = []
                for _record_index, (context, sentence, answer) in vit5_jobs:
                    try:
                        outputs.append(generator.question(context, sentence, answer))
                    except Exception as error:
                        outputs.append(error)
            question_generation_ms += (time.perf_counter() - question_started) * 1000
            question_calls += len(vit5_jobs)
            for (record_index, _job), output in zip(vit5_jobs, outputs):
                if isinstance(output, str) and output.strip():
                    batch_records[record_index]["question"] = output
                    questions_prepared += 1
                    if fast_mode:
                        vit5_question_count += 1
                else:
                    empty_questions += 1
            log.info("mcq_vit5_batch_timing batch=%d candidates=%d generated=%d elapsed_ms=%.3f",
                     batch_index, len(vit5_jobs),
                     sum(isinstance(value, str) and bool(value.strip()) for value in outputs),
                     question_generation_ms)

        batch = [record for record in batch_records if record.get("question")]
        batch_sizes.append(len(batch))

        if not batch:
            if len(batch_records) < batch_limit:
                break
            continue
        if mcq_service is None:
            mcq_service = MCQGeminiService()
        batches_sent += 1
        gemini_started = time.perf_counter()
        try:
            response = mcq_service.generate(batch)
        finally:
            gemini_call_ms = (time.perf_counter() - gemini_started) * 1000
            log.info(
                "mcq_batch_timing batch=%d candidates=%d "
                "question_generation_ms=%.3f gemini_call_ms=%.3f",
                batch_index, len(batch), question_generation_ms, gemini_call_ms)
        generated = _validate_batch_mapping(response, batch)
        accepted_in_batch = 0
        rejected_in_batch = 0
        skipped_in_batch = 0
        processed_in_batch = 0
        for candidate in batch:
            if len(quiz) >= limit:
                skipped_in_batch += len(batch) - processed_in_batch
                break
            processed_in_batch += 1
            if (candidate["correct_answer"] in used_answers
                    or candidate["evidence"] in used_sentences):
                skipped_in_batch += 1
                continue
            result = generated[candidate["candidate_id"]]
            if getattr(result, "accepted", None) is not True:
                rejected_count += 1
                rejected_in_batch += 1
                category = getattr(result, "category", None)
                reason = (category if category in {"distractor_invalid", "assessment_invalid"}
                          else "gemini_not_accepted")
                assessment = getattr(result, "assessment", None)
                failed_criteria = tuple(
                    name for attribute, name in _GEMINI_CRITERIA
                    if getattr(assessment, attribute, None) is False
                ) if reason == "gemini_not_accepted" else ()
                answer_kind = candidate["answer_kind"]
                if answer_kind not in _ANSWER_KINDS:
                    answer_kind = "unknown"
                rejection_counts[(reason, answer_kind, failed_criteria)] += 1
                continue
            wrong = getattr(result, "distractors", None)
            if (not isinstance(wrong, (tuple, list)) or len(wrong) != 3
                    or any(not isinstance(value, str) or not value.strip() for value in wrong)):
                rejected_count += 1
                rejected_in_batch += 1
                answer_kind = candidate["answer_kind"]
                if answer_kind not in _ANSWER_KINDS:
                    answer_kind = "unknown"
                rejection_counts[("invalid_distractors", answer_kind, ())] += 1
                continue
            answer = candidate["correct_answer"]
            options = list(wrong) + [answer]
            random.shuffle(options)
            item = {"question": candidate["question"], "options": options,
                    "correct": options.index(answer), "evidence": candidate["evidence"]}
            status, reasons = validate(
                item, candidate["context"], [q["question"] for q in quiz], generator.mode)
            if status not in ALLOWED or _MULTIPLE_ANSWER_WARNING in reasons:
                rejected_count += 1
                rejected_in_batch += 1
                answer_kind = candidate["answer_kind"]
                if answer_kind not in _ANSWER_KINDS:
                    answer_kind = "unknown"
                if status not in ALLOWED:
                    fixed_reasons = tuple(sorted({
                        reason for reason in reasons
                        if isinstance(reason, str) and reason != _MULTIPLE_ANSWER_WARNING
                    }))
                    rejection_counts[("validator_fail", answer_kind, fixed_reasons)] += 1
                if _MULTIPLE_ANSWER_WARNING in reasons:
                    rejection_counts[("multiple_answer_warning", answer_kind,
                                      (_MULTIPLE_ANSWER_WARNING,))] += 1
                continue
            quiz.append({**item, "status": status, "warnings": reasons})
            used_answers.add(answer)
            used_sentences.add(candidate["evidence"])
            accepted_in_batch += 1
        log.info(
            "mcq_batch_completed batch=%d candidates=%d accepted=%d rejected=%d skipped=%d",
            batch_index, len(batch), accepted_in_batch, rejected_in_batch, skipped_in_batch)
    for (reason, answer_kind, details), count in sorted(rejection_counts.items()):
        if reason == "gemini_not_accepted":
            log.info(
                "mcq_candidate_rejected reason=%s answer_kind=%s count=%d failed_criteria=%s",
                reason, answer_kind, count, ",".join(details) or "none")
        elif reason == "validator_fail":
            log.info(
                "mcq_candidate_rejected reason=%s answer_kind=%s count=%d validator_reasons=%s",
                reason, answer_kind, count, "|".join(details) or "none")
        else:
            log.info("mcq_candidate_rejected reason=%s answer_kind=%s count=%d",
                     reason, answer_kind, count)
    elapsed = time.monotonic() - started
    log.info(
        "mcq_generation_completed candidate_count=%d candidates_examined=%d "
        "question_calls=%d prepared=%d empty_questions=%d duplicate_skipped=%d "
        "template_candidates=%d vit5_questions=%d batches_sent=%d batch_sizes=%s "
        "total_mcq_seconds=%.3f status=%s accepted=%d missing=%d rejected=%d",
        len(items), candidates_examined, question_calls, questions_prepared,
        empty_questions, duplicate_candidates_skipped, template_count, vit5_question_count,
        batches_sent, ",".join(map(str, batch_sizes)), elapsed,
        "timeout" if timed_out else "completed", len(quiz), max(0, limit - len(quiz)),
        rejected_count)
    return MCQQuizResult(quiz, requested=limit, timed_out=timed_out, fast_mode=fast_mode)
