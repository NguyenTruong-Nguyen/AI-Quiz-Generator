import random

from . import answers, distractors, document
from .validator import ALLOWED, validate


def build_quiz(text, generator, limit=5):
    items = []
    for context in document.chunk(document.clean(text)):
        for sentence in document.sentences(context):
            items += [(context, sentence, a, k) for a, k in answers.extract(sentence)]
    rank = {"date": 0, "year": 1, "number": 2, "name": 3, "phrase": 4}
    pool = [(a, k) for _, _, a, k in items]
    random.shuffle(items)
    items.sort(key=lambda x: rank[x[3]])
    quiz, used_answers, used_sentences = [], set(), set()
    for context, sentence, answer, kind in items:
        if len(quiz) >= limit:
            break
        if answer in used_answers or sentence in used_sentences:
            continue
        wrong = distractors.make(answer, kind, pool)
        if not wrong:
            continue
        question = generator.question(context, sentence, answer)
        options = wrong + [answer]
        random.shuffle(options)
        item = {"question": question, "options": options,
                "correct": options.index(answer), "evidence": sentence}
        status, reasons = validate(item, context,
                                   [q["question"] for q in quiz], generator.mode)
        if status not in ALLOWED:
            continue
        quiz.append({**item, "status": status, "warnings": reasons})
        used_answers.add(answer)
        used_sentences.add(sentence)
    return quiz
