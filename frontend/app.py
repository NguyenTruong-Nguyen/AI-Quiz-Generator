from copy import deepcopy
from datetime import datetime
import html
import os

import requests
import streamlit as st


API = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


st.set_page_config(page_title="AI Quiz Generator", page_icon="◈", layout="wide")
STREAMLIT_CSS = """
    <style>
      :root {color-scheme: light; --text-secondary: #526487;}
      [data-testid="stAppViewContainer"] {
        background-color: #F4F7FF;
        background-image:
          radial-gradient(650px circle at 8% 0%, rgba(6, 182, 212, .12), transparent 62%),
          radial-gradient(680px circle at 95% 0%, rgba(124, 58, 237, .12), transparent 62%),
          linear-gradient(180deg, #F7F9FF 0%, #F4F7FF 100%);
        color: #172554;
      }
      [data-testid="stHeader"] {
        background: transparent !important;
        border-bottom: 0;
      }
      /* The transparent Streamlit header overlaps the app header: let clicks pass through it. */
      [data-testid="stHeader"], [data-testid="stHeader"] * {pointer-events:none;}
      [data-testid="stHeader"] button, [data-testid="stHeader"] a {pointer-events:auto;}
      [data-testid="stAppDeployButton"], [data-testid="stMainMenuButton"] {display:none !important;}
      .block-container {max-width: 1500px; padding: .55rem 1.35rem 2rem;}
      h1, h2, h3, [data-testid="stMarkdownContainer"] h1,
      [data-testid="stMarkdownContainer"] h2 {color: #172554; letter-spacing: -0.025em;}
      body, .stApp {font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;}
      [data-testid="stVerticalBlock"].st-key-app-header {
        padding: .65rem .9rem;
        margin-bottom: .5rem;
        background: rgba(255,255,255,.84);
        border: 1px solid #DCE4F2;
        border-radius: 16px;
        box-shadow: 0 3px 12px rgba(23,37,84,.035);
      }
      .st-key-app-header [data-testid="stButton"] {display:flex;justify-content:flex-end;}
      .st-key-app-header [data-testid="stMarkdownContainer"] {margin-bottom:0;}
      .brand-lockup {display:flex;flex-wrap:wrap;align-items:center;gap:.7rem;color:#101B43;font-size:1.2rem;font-weight:760;letter-spacing:-.035em;line-height:1.25;}
      .brand-mark {display:inline-flex;flex:0 0 2.35rem;width:2.35rem;height:2.35rem;align-items:center;justify-content:center;}
      .brand-shape {position:relative;display:block;width:35px;height:31px;}
      .brand-shape::before {content:"";position:absolute;inset:1px 3px 1px 0;background:linear-gradient(135deg,#A855F7 0%,#5145E5 52%,#06B6D4 100%);clip-path:polygon(43% 0,100% 100%,73% 100%,49% 43%,23% 100%,0 100%);}
      .brand-shape::after {content:"";position:absolute;right:0;bottom:1px;width:18px;height:12px;background:#5145E5;clip-path:polygon(33% 0,100% 100%,0 100%);}
      .workspace-chip {display:inline-flex;align-items:center;gap:.4rem;padding:.3rem .72rem;border-radius:999px;background:#EEEAFE;color:#7C3AED;font-size:.82rem;font-weight:700;}
      .hero-grid {padding:1.15rem 1.15rem .5rem;}
      .hero-copy {max-width:680px;padding:.35rem 0 .55rem;}
      .hero-badge {display:inline-block;padding:.34rem .9rem;border-radius:999px;background:linear-gradient(100deg,#5145E5,#7C3AED 66%,#2995F0);color:#fff;font-size:.82rem;font-weight:720;letter-spacing:.01em;}
      .hero-copy h1 {margin:.65rem 0 .45rem;font-size:clamp(2.1rem,3.25vw,2.7rem);line-height:1.08;letter-spacing:-.045em;color:#101B43;}
      .hero-copy p {margin:0;color:#33456F;font-size:1.05rem;line-height:1.55;}
      .hero-art {min-height:225px;display:flex;align-items:center;justify-content:center;}
      .hero-scene {position:relative;width:min(100%,450px);height:235px;}
      .hero-orbit {position:absolute;left:3%;right:3%;top:65px;height:160px;border:2px solid #B8B0FF;border-radius:50%;transform:rotate(-6deg);}
      .hero-orbit::after {content:"";position:absolute;inset:19px 28px;border:2px solid #B9E9F5;border-radius:50%;}
      .hero-document {position:absolute;z-index:2;left:50%;top:19px;transform:translateX(-50%) rotate(6deg);width:178px;height:220px;padding:29px 22px;display:grid;grid-template-columns:22px 1fr;grid-auto-rows:14px;gap:7px 11px;border:1px solid #E2E7F7;border-radius:22px;background:linear-gradient(145deg,#fff,#F0F2FF);box-shadow:0 17px 34px rgba(73,79,180,.2);}
      .hero-check {width:20px;height:20px;display:flex;align-items:center;justify-content:center;border-radius:6px;background:#5145E5;color:white;font-size:.9rem;font-weight:800;}
      .hero-check.blue {background:#4F8BFF;}.hero-check.cyan {background:#06B6D4;}
      .hero-document span {height:7px;margin-top:5px;border-radius:8px;background:#A9B5DA;}.hero-document i {height:5px;margin-top:-2px;border-radius:8px;background:#D5DCEF;}
      .hero-float {position:absolute;z-index:3;width:78px;height:78px;display:flex;align-items:center;justify-content:center;border-radius:21px;color:#fff;font-size:2rem;font-weight:800;box-shadow:0 12px 25px rgba(69,71,170,.19);}
      .hero-float.brain {left:8%;top:27px;background:linear-gradient(140deg,#9B6CF8,#6339E7);transform:rotate(-7deg);}
      .hero-float.chart {right:7%;top:112px;background:linear-gradient(140deg,#28D6E8,#138DDB);transform:rotate(6deg);}
      .hero-sparkle {position:absolute;z-index:4;color:#9586F5;font-size:1.35rem;}.hero-sparkle.one {left:3%;top:130px;}.hero-sparkle.two {right:13%;top:18px;}
      .intro-actions {margin-top:1.15rem;}
      .feature-title {font-weight:760;color:#172554;font-size:1rem;}
      .feature-copy {color:#526487;font-size:.9rem;line-height:1.35;}
      .feature-icon {width:2.5rem;height:2.5rem;display:inline-flex;align-items:center;justify-content:center;border-radius:50%;color:#fff;font-size:1.18rem;font-weight:800;}
      .feature-row {min-height:82px;display:flex;align-items:center;gap:.85rem;padding:.35rem .55rem;}
      .feature-text {min-width:0;flex:1;}
      .feature-text strong {display:block;color:#172554;font-size:.98rem;line-height:1.2;margin-bottom:.35rem;}
      .feature-text p {margin:0;color:var(--text-secondary);font-size:.87rem;line-height:1.3;}
      .feature-arrow {color:#5145E5;font-size:1.8rem;line-height:1;}
      .feature-icon.violet {background:linear-gradient(135deg,#8B5CF6,#6039E8);}
      .feature-icon.blue {background:linear-gradient(135deg,#38BDF8,#1677ED);}
      .feature-icon.cyan {background:linear-gradient(135deg,#22D3EE,#0891B2);}
      /* Streamlit 1.69 container keys provide stable scoped card selectors. */
      .st-key-setup-card,
      .st-key-quiz-empty-state,
      .st-key-history-empty-card,
      .st-key-feature-violet,
      .st-key-feature-blue,
      .st-key-feature-cyan,
      [class*="st-key-history-card-"] {
        background: #FFFFFF;
        border: 1px solid #DCE4F2 !important;
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(23, 37, 84, .055);
      }
      [data-testid="stBaseButton-primary"] {
        color: #FFFFFF !important; background: linear-gradient(100deg,#5145E5,#6538E7) !important;
        border: 1px solid #5145E5 !important;
        border-radius: 12px; min-height: 2.65rem; font-weight: 700;
        box-shadow: 0 5px 14px rgba(81,69,229,.19);
      }
      [data-testid="stBaseButton-secondary"] {
        border-radius: 12px; border-color: #CFC6FF !important;
        color: #7C3AED !important; background:#fff !important;
      }
      .st-key-intro-hero [data-testid="stBaseButton-secondary"]::before {content:"◷  ";}
      [data-testid="stProgressBarTrack"] {background:#DCE4F2 !important;border-radius:999px;}
      [data-testid="stProgressBarTrack"] > div {background:linear-gradient(90deg,#5145E5,#7C3AED);border-radius:999px;}
      [data-testid="stTabs"] button[aria-selected="true"] {
        color: #5145E5 !important; background: #F0EDFF;
        border-bottom-color: #5145E5 !important;
      }
      [data-testid="stRadio"] label:has(input[type="radio"]:checked) {
        color: #5145E5; background: #F0EDFF; border-radius: 10px;
      }
      [data-testid="stFileUploaderDropzone"] {
        background: rgba(6, 182, 212, .065) !important;
        border: 1px dashed #06B6D4 !important;
        border-radius: 12px;
      }
      [data-testid="stTextAreaRootElement"],
      [data-testid="stNumberInputContainer"] {
        background: #FFFFFF !important; border: 1px solid #D5DEED !important;
        border-radius: 10px !important;
      }
      [data-testid="stTextAreaRootElement"]:focus-within,
      [data-testid="stNumberInputContainer"]:focus-within {
        border-color: #5145E5 !important;
        box-shadow: 0 0 0 3px rgba(81, 69, 229, .13) !important;
      }
      [data-testid="stTextAreaRootElement"] textarea,
      [data-testid="stNumberInputField"] {background: transparent !important; color: #172554;}
      [data-testid="stWidgetLabel"] p {color: #26395F; font-weight: 650;}
      [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
      [data-testid="stFileUploaderDropzone"] p,
      [data-testid="stFileUploaderDropzone"] small,
      .history-meta, .empty-state p, .feature-text p {
        color:var(--text-secondary) !important;
      }
      [data-testid="stTextAreaRootElement"] textarea::placeholder,
      [data-testid="stTextInputRootElement"] input::placeholder {color:var(--text-secondary) !important;opacity:1;}
      [data-testid="stAlert"] {border-radius:12px;}
      .st-key-quiz-empty-state {min-height:510px;}
      .st-key-quiz-empty-state {justify-content:center;align-items:center;text-align:center;}
      .st-key-history-empty-card {align-items:center;text-align:center;}
      .st-key-history-empty-card [data-testid="stMarkdownContainer"],
      .st-key-history-empty-card [data-testid="stHeading"] {text-align:center;}
      .st-key-history-empty-card [data-testid="stCaptionContainer"] {text-align:center;}
      .st-key-history-empty-card [data-testid="stButton"] {display:flex;justify-content:center;}
      .empty-state {min-height:455px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:1.2rem;}
      .empty-illustration {position:relative;width:min(100%,310px);height:145px;margin:0 auto .65rem;}
      .empty-cloud {position:absolute;left:6%;right:6%;bottom:17px;height:88px;border-radius:55% 48% 34% 36%;background:linear-gradient(120deg,#E8F8FF,#F0EEFF 60%,#E9F6FF);}
      .empty-note {position:absolute;left:31%;top:17px;width:120px;height:98px;padding:23px 16px;display:flex;flex-direction:column;gap:10px;border:2px solid #C9C5FF;border-radius:14px;background:white;transform:rotate(-7deg);box-shadow:0 10px 18px rgba(93,101,194,.1);}
      .empty-note i {height:6px;width:75%;border-radius:5px;background:#C6CBE0;}.empty-note i:first-child {width:49%;height:7px;background:#8B75F4;}
      .empty-sparkle {position:absolute;left:56%;top:53px;width:48px;height:48px;display:flex;align-items:center;justify-content:center;border-radius:50%;background:linear-gradient(135deg,#8B5CF6,#5145E5);color:white;font-size:1.7rem;box-shadow:0 9px 17px rgba(81,69,229,.23);}
      .empty-dot {position:absolute;width:13px;height:13px;border:2px solid #BFC4FF;border-radius:50%;}.empty-dot.left {left:19%;bottom:28px;}.empty-dot.right {right:18%;bottom:42px;}
      .empty-state h2 {font-size:1.55rem;margin:.3rem 0;color:#172554;}
      .empty-state p {max-width:440px;line-height:1.5;}
      .history-intro {display:flex;align-items:center;gap:.8rem;margin:.35rem 0 .2rem;}
      .history-symbol {width:2.8rem;height:2.8rem;display:flex;align-items:center;justify-content:center;border-radius:50%;background:#EEEAFE;color:#7C3AED;font-size:1.35rem;}
      .history-meta {font-size:.88rem;}
      .history-progress-label {font-size:.84rem;color:#33456F;font-weight:650;margin-bottom:.25rem;}
      .empty-steps {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.6rem;width:min(100%,560px);margin:1rem auto 0;text-align:left;}
      .empty-step {display:flex;align-items:center;gap:.65rem;padding:.65rem .75rem;border:1px solid #DCE4F2;border-radius:12px;background:#FFFFFF;color:var(--text-secondary);font-size:.9rem;line-height:1.35;}
      .empty-step-number {flex:0 0 1.65rem;width:1.65rem;height:1.65rem;display:inline-flex;align-items:center;justify-content:center;border-radius:50%;background:#EEEAFE;color:#5145E5;font-weight:750;}
      @media (max-width: 1100px) {
        /* Brand on one row, navigation below; buttons wrap when space runs out. */
        .st-key-app-header [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
        .st-key-app-header [data-testid="stColumn"] {
          flex:1 1 100% !important;width:100% !important;min-width:0 !important;
        }
        .st-key-app-header [data-testid="stColumn"] [data-testid="stColumn"] {
          flex:1 1 11rem !important;width:auto !important;
        }
      }
      @media (max-width: 1100px) {
        .st-key-workspace-layout [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
        .st-key-workspace-layout > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
          flex:1 1 100% !important;width:100% !important;min-width:0 !important;
        }
      }
      @media (max-width: 800px) {
        .block-container {padding: .45rem .75rem 1.4rem;}
        .hero-grid {padding:.75rem .15rem .4rem;}
        .hero-copy {padding:.25rem 0 .45rem;}
        .hero-art {min-height:150px;}
        .hero-scene {height:170px;transform:scale(.82);transform-origin:top center;}
        .feature-row {min-height:68px;}
        .intro-actions [data-testid="stHorizontalBlock"] {gap:.4rem;}
        .st-key-quiz-empty-state {min-height:300px;}
        .empty-state {min-height:260px;}
        .empty-steps {grid-template-columns:1fr;max-width:440px;}
      }
    </style>
"""
st.html(STREAMLIT_CSS)

HERO_ART = """<div class="hero-scene" role="img" aria-label="Question document illustration">
  <div class="hero-orbit"></div>
  <div class="hero-document">
    <div class="hero-check">&#10003;</div><span></span><i></i>
    <div class="hero-check blue">&#10003;</div><span></span><i></i>
    <div class="hero-check cyan">&#10003;</div><span></span><i></i>
    <div class="hero-check cyan">&#10003;</div><span></span>
  </div>
  <div class="hero-float brain">&#10022;</div>
  <div class="hero-float chart">&#9638;</div>
  <div class="hero-sparkle one">&#10022;</div><div class="hero-sparkle two">&#10022;</div>
</div>"""

BRAND_MARK = '<span class="brand-shape" aria-hidden="true"></span>'

EMPTY_ART = """<div class="empty-illustration" aria-hidden="true">
  <div class="empty-cloud"></div>
  <div class="empty-note"><i></i><i></i><i></i></div>
  <div class="empty-sparkle">&#10022;</div>
  <span class="empty-dot left"></span><span class="empty-dot right"></span>
</div>"""

def _init_state():
    defaults = {
        "page": "intro",
        "quiz": None,
        "active_quiz_id": None,
        "quiz_history": {},
        "mcq_states": {},
        "mcq_feedback": {},
        "mcq_errors": {},
        "essay_drafts": {},
        "essay_results": {},
        "essay_errors": {},
        "uploaded_file_bytes": None,
        "uploaded_file_name": None,
        "upload_error": None,
        "requirements": "",
        "mcq_count": 5,
        "essay_count": 3,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _request_json(path, *, data=None, json_body=None, files=None, timeout=60, on_error=None):
    def report_error(message):
        if on_error is None:
            st.error(message)
        else:
            on_error(message)

    try:
        response = requests.post(
            API + path, data=data, json=json_body, files=files, timeout=timeout)
    except requests.RequestException:
        report_error("Không kết nối được backend. Hãy kiểm tra server và thử lại.")
        return None

    if not response.ok:
        if getattr(response, "status_code", None) in (404, 410):
            report_error("Bài kiểm tra đã hết hạn. Bài nháp của bạn vẫn được giữ lại.")
            return None
        detail = "Backend không thể xử lý yêu cầu. Vui lòng thử lại."
        try:
            payload = response.json()
        except (ValueError, TypeError):
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
            detail = payload["detail"]
        report_error(detail)
        return None

    try:
        payload = response.json()
    except (ValueError, TypeError):
        report_error("Backend trả về dữ liệu không hợp lệ.")
        return None
    if not isinstance(payload, dict):
        report_error("Backend trả về dữ liệu không hợp lệ.")
        return None
    return payload


def _remember_uploaded_file(uploaded_file):
    if uploaded_file is None:
        return
    filename = getattr(uploaded_file, "name", "")
    suffix = os.path.splitext(filename)[1].lower()
    content = uploaded_file.getvalue()
    if suffix not in {".pdf", ".txt"}:
        st.session_state.uploaded_file_name = None
        st.session_state.uploaded_file_bytes = None
        st.session_state.upload_error = "Vui lòng chọn tệp PDF hoặc TXT."
        return
    if len(content) > MAX_UPLOAD_BYTES:
        st.session_state.uploaded_file_name = None
        st.session_state.uploaded_file_bytes = None
        st.session_state.upload_error = "Tệp vượt quá dung lượng tối đa 5 MB."
        return
    st.session_state.uploaded_file_name = filename
    st.session_state.uploaded_file_bytes = content
    st.session_state.upload_error = None


def _capture_uploaded_file():
    _remember_uploaded_file(st.session_state.get("quiz_file"))


def _save_requirement_input():
    st.session_state.requirements = st.session_state.get("requirements_widget", "")


def _save_mcq_count_input():
    st.session_state.mcq_count = st.session_state.get("mcq_count_widget", 5)


def _save_essay_count_input():
    st.session_state.essay_count = st.session_state.get("essay_count_widget", 3)


def _clear_uploaded_file():
    st.session_state.uploaded_file_name = None
    st.session_state.uploaded_file_bytes = None
    st.session_state.upload_error = None
    if "quiz_file" in st.session_state:
        st.session_state.quiz_file = None


def _answered_count():
    mcq_answered = sum(
        state.get("selected_answer_index") is not None
        for state in st.session_state.get("mcq_states", {}).values()
    )
    essay_answered = sum(
        bool(answer.strip()) if isinstance(answer, str) else False
        for answer in st.session_state.get("essay_drafts", {}).values()
    )
    return mcq_answered + essay_answered


def _total_question_count(quiz):
    return len(quiz.get("mcq_questions", [])) + len(quiz.get("essay_questions", []))


def _mcq_model_label(quiz=None):
    mode = quiz.get("mode") if isinstance(quiz, dict) else None
    if mode == "model":
        return "ViT5"
    if mode == "demo":
        return "Demo"
    return "Chưa xác định"


def _save_active_record():
    quiz = st.session_state.get("quiz")
    quiz_id = st.session_state.get("active_quiz_id")
    if not quiz or not quiz_id:
        return
    history = st.session_state.quiz_history
    previous = history.get(quiz_id, {})
    history[quiz_id] = {
        "quiz": deepcopy(quiz),
        "file_name": st.session_state.get("active_file_name")
        or previous.get("file_name") or "Không rõ tên tài liệu",
        "created_at": previous.get("created_at")
        or st.session_state.get("active_created_at")
        or "Không rõ thời gian",
        "mcq_states": deepcopy(st.session_state.get("mcq_states", {})),
        "mcq_feedback": deepcopy(st.session_state.get("mcq_feedback", {})),
        "mcq_errors": deepcopy(st.session_state.get("mcq_errors", {})),
        "essay_drafts": deepcopy(st.session_state.get("essay_drafts", {})),
        "essay_results": deepcopy(st.session_state.get("essay_results", {})),
        "essay_errors": deepcopy(st.session_state.get("essay_errors", {})),
    }


def _new_quiz(payload):
    if (not isinstance(payload.get("id"), str)
            or not isinstance(payload.get("mcq_questions"), list)
            or not isinstance(payload.get("essay_questions"), list)):
        st.error("Backend trả về cấu trúc bài kiểm tra không hợp lệ.")
        return
    _save_active_record()
    st.session_state.quiz = payload
    st.session_state.active_quiz_id = payload["id"]
    st.session_state.active_file_name = st.session_state.get("uploaded_file_name")
    st.session_state.active_created_at = datetime.now().strftime("%d/%m/%Y, %H:%M")
    st.session_state.mcq_states = {
        index: {"selected_answer_index": question.get("selected_answer_index"),
                "is_correct": question.get("is_correct")}
        for index, question in enumerate(payload["mcq_questions"])
    }
    st.session_state.mcq_feedback = {}
    st.session_state.mcq_errors = {}
    st.session_state.essay_drafts = {}
    st.session_state.essay_results = {}
    st.session_state.essay_errors = {}
    st.session_state.page = "quiz"
    _save_active_record()


def _mcq_widget_key(quiz_id, index):
    return f"mcq-{quiz_id}-{index}"


def _essay_state_key(quiz_id, question_id):
    return f"{quiz_id}:{question_id}"


def _essay_widget_key(quiz_id, question_id):
    return f"essay-{quiz_id}-{question_id}"


def _submit_mcq(quiz_id, index, retry=False):
    quiz = st.session_state.get("quiz")
    if not quiz or quiz.get("id") != quiz_id:
        return
    selected = st.session_state.get(_mcq_widget_key(quiz_id, index))
    if selected is None:
        return
    state = st.session_state.mcq_states.setdefault(
        index, {"selected_answer_index": None, "is_correct": None})
    previous_selection = state.get("selected_answer_index")
    if previous_selection != selected:
        state["selected_answer_index"] = selected
        state["is_correct"] = None
        st.session_state.mcq_feedback.pop(index, None)
        st.session_state.mcq_errors.pop(index, None)
    elif not retry and index not in st.session_state.mcq_errors:
        return

    errors = []
    response = _request_json(
        f"/quiz/{quiz_id}/answer",
        json_body={"question_index": index, "selected_answer_index": selected},
        timeout=30,
        on_error=errors.append,
    )
    if response is None:
        st.session_state.mcq_errors[index] = (
            errors[-1] if errors else "Không thể chấm lựa chọn này. Hãy thử lại.")
        _save_active_record()
        return
    state["selected_answer_index"] = selected
    state["is_correct"] = response.get("is_correct")
    st.session_state.mcq_feedback[index] = {
        "selected_answer_index": selected,
        "response": response,
    }
    st.session_state.mcq_errors.pop(index, None)
    _save_active_record()


def _essay_changed(quiz_id, question_id):
    key = _essay_widget_key(quiz_id, question_id)
    state_key = _essay_state_key(quiz_id, question_id)
    st.session_state.essay_drafts[state_key] = st.session_state.get(key, "")
    st.session_state.essay_results.pop(state_key, None)
    st.session_state.essay_errors.pop(state_key, None)
    _save_active_record()


def _grade_essay(quiz_id, question_id):
    key = _essay_widget_key(quiz_id, question_id)
    state_key = _essay_state_key(quiz_id, question_id)
    answer = st.session_state.get(key, "")
    st.session_state.essay_drafts[state_key] = answer
    previous = st.session_state.essay_results.get(state_key)
    if previous and previous.get("answer") == answer:
        return
    errors = []
    response = _request_json(
        f"/quiz/{quiz_id}/essay/{question_id}/grade",
        json_body={"answer": answer},
        timeout=180,
        on_error=errors.append,
    )
    if response is not None:
        st.session_state.essay_results[state_key] = {
            "answer": answer,
            "response": response,
        }
        st.session_state.essay_errors.pop(state_key, None)
    else:
        st.session_state.essay_errors[state_key] = (
            errors[-1] if errors else "Không thể chấm câu trả lời. Hãy thử lại.")
    _save_active_record()


def _render_evidence(evidence_items, *, title):
    if not isinstance(evidence_items, list) or not evidence_items:
        return
    st.markdown(f"**{title}**")
    for evidence in evidence_items:
        if not isinstance(evidence, dict):
            continue
        filename = evidence.get("source_filename")
        if isinstance(filename, str) and filename.strip():
            st.caption(f"Nguồn: {filename}")
        locations = []
        page = evidence.get("page_number")
        if type(page) is int and page > 0:
            locations.append(f"Trang PDF {page}")
        paragraph = evidence.get("paragraph_number")
        if type(paragraph) is int and paragraph > 0:
            locations.append(f"Đoạn {paragraph}")
        line_start = evidence.get("line_start")
        line_end = evidence.get("line_end")
        if (type(line_start) is int and line_start > 0
                and type(line_end) is int and line_end >= line_start):
            locations.append(f"Dòng TXT {line_start}–{line_end}")
        if locations:
            st.caption(", ".join(locations))
        quote = evidence.get("quote")
        if isinstance(quote, str) and quote.strip():
            st.markdown("> " + quote.replace("\n", "\n> "))


def _render_essay_result(result):
    if not isinstance(result, dict):
        return
    statuses = {
        "correct": (st.success, "Đúng"),
        "partially_correct": (st.warning, "Đúng một phần"),
        "incorrect": (st.error, "Chưa đúng"),
    }
    status = statuses.get(result.get("status"))
    if status:
        status[0](status[1])
    if isinstance(result.get("feedback"), str) and result["feedback"].strip():
        st.markdown("**Nhận xét**")
        st.write(result["feedback"])
    if result.get("correct_content"):
        st.markdown("**Ý trả lời đúng**")
        for item in result["correct_content"]:
            st.write(f"• {item}")
    if result.get("missing_or_incorrect"):
        st.markdown("**Ý còn thiếu hoặc chưa đúng**")
        for item in result["missing_or_incorrect"]:
            st.write(f"• {item}")
    if isinstance(result.get("reference_answer"), str) and result["reference_answer"].strip():
        st.markdown("**Đáp án tham khảo**")
        st.write(result["reference_answer"])
    if result.get("suggestions"):
        st.markdown("**Gợi ý cải thiện**")
        for item in result["suggestions"]:
            st.write(f"• {item}")
    _render_evidence(result.get("evidence"), title="Bằng chứng nguồn đã xác minh")


def _render_mcq_question(quiz, index, question):
    quiz_id = quiz["id"]
    st.markdown(f"**Câu {index + 1}. {question['question']}**")
    warnings = [
        warning for warning in question.get("warnings", [])
        if warning != "có thể có nhiều đáp án đúng"
    ]
    if warnings:
        st.warning("Lưu ý: " + "; ".join(warnings))
    options = question.get("options", [])
    state = st.session_state.mcq_states.setdefault(
        index, {"selected_answer_index": None, "is_correct": None})
    st.caption("Đã trả lời" if state.get("selected_answer_index") is not None else "Chưa trả lời")
    selected = st.radio(
        "Chọn một đáp án",
        options=list(range(len(options))),
        index=state.get("selected_answer_index"),
        key=_mcq_widget_key(quiz_id, index),
        format_func=lambda answer_index, values=options:
            f"{'ABCD'[answer_index]}. {values[answer_index]}",
        on_change=_submit_mcq,
        args=(quiz_id, index),
        label_visibility="collapsed",
    )
    feedback_record = st.session_state.mcq_feedback.get(index)
    if (feedback_record and feedback_record.get("selected_answer_index") == selected
            and selected is not None):
        feedback = feedback_record["response"]
        correct_answer = feedback.get("correct_answer")
        if feedback.get("is_correct"):
            message = "✓ Đáp án đúng"
            if correct_answer is not None:
                message += f": {correct_answer}"
            st.success(message)
        else:
            selected_label = options[selected] if 0 <= selected < len(options) else None
            if selected_label is not None:
                st.error(f"✕ Bạn đã chọn: {selected_label}")
            else:
                st.error("✕ Bạn đã chọn đáp án chưa chính xác.")
            if correct_answer is not None:
                st.success(f"✓ Đáp án đúng: {correct_answer}")
        source = feedback.get("source_evidence")
        if isinstance(source, str) and source.strip():
            st.markdown("**Dẫn chứng**")
            st.markdown("> " + source.replace("\n", "\n> "))
        elif isinstance(source, dict):
            _render_evidence([source], title="Dẫn chứng")
        elif isinstance(source, list):
            _render_evidence(source, title="Dẫn chứng")
    if index in st.session_state.mcq_errors:
        st.error(st.session_state.mcq_errors[index])
        st.button(
            "Thử lại chấm câu này",
            key=f"retry-mcq-{quiz_id}-{index}",
            on_click=_submit_mcq,
            args=(quiz_id, index, True),
        )


def _render_essay_question(quiz, index, question):
    quiz_id = quiz["id"]
    question_id = question["question_id"]
    state_key = _essay_state_key(quiz_id, question_id)
    st.markdown(f"**Câu {index + 1}. {question['question']}**")
    if state_key in st.session_state.essay_results:
        st.caption("Đã nộp và nhận xét")
    elif st.session_state.essay_drafts.get(state_key, "").strip():
        st.caption("Đã nhập câu trả lời")
    else:
        st.caption("Chưa trả lời")
    answer_key = _essay_widget_key(quiz_id, question_id)
    if answer_key not in st.session_state:
        st.session_state[answer_key] = st.session_state.essay_drafts.get(state_key, "")
    answer = st.text_area(
        "Câu trả lời",
        key=answer_key,
        max_chars=12000,
        height=150,
        on_change=_essay_changed,
        args=(quiz_id, question_id),
    )
    previous = st.session_state.essay_results.get(state_key)
    already_graded = previous is not None and previous.get("answer") == answer
    submitted = st.button(
        "Nộp và nhận xét",
        key=f"grade-{quiz_id}-{question_id}",
        type="primary",
        disabled=already_graded or not answer.strip(),
    )
    if submitted:
        with st.spinner("Đang chấm câu trả lời…"):
            _grade_essay(quiz_id, question_id)
        st.rerun()
    if state_key in st.session_state.essay_errors:
        st.error(st.session_state.essay_errors[state_key])
    if already_graded:
        _render_essay_result(previous["response"])


def _render_quiz(quiz):
    counts = quiz.get("counts", {})
    mcq_generation = quiz.get("mcq_generation", {})
    if mcq_generation.get("timed_out"):
        generated = mcq_generation.get("generated", len(quiz.get("mcq_questions", [])))
        requested = mcq_generation.get("requested", generated)
        missing = mcq_generation.get("missing", max(0, requested - generated))
        st.warning(
            f"Táº¡o tráº¯c nghiá»‡m dá»«ng do giá»›i háº¡n thá»i gian: "
            f"Ä‘Ã£ táº¡o {generated}/{requested} cÃ¢u, cÃ²n thiáº¿u {missing}. "
            "CÃ¡c cÃ¢u tá»± luáº­n Ä‘Ã£ táº¡o váº«n Ä‘Æ°á»£c giá»¯ láº¡i."
        )
    total = _total_question_count(quiz)
    answered = min(_answered_count(), total)
    st.caption(f"Đã trả lời {answered}/{total} câu")
    st.progress(answered / total if total else 0.0)

    mcq_questions = quiz.get("mcq_questions", [])
    essay_questions = quiz.get("essay_questions", [])
    mcq_label = f"Trắc nghiệm · {len(mcq_questions)}"
    essay_label = f"Tự luận · {len(essay_questions)}"
    tabs = st.tabs([mcq_label, essay_label])
    with tabs[0]:
        if not mcq_questions:
            st.info("Bài kiểm tra này không có câu trắc nghiệm.")
        for index, question in enumerate(mcq_questions):
            with st.container(border=True):
                _render_mcq_question(quiz, index, question)
    with tabs[1]:
        if not essay_questions:
            st.info("Bài kiểm tra này không có câu tự luận.")
        for index, question in enumerate(essay_questions):
            with st.container(border=True):
                _render_essay_question(quiz, index, question)


def _continue_to_setup():
    st.session_state.page = "setup"


def _go_to_history():
    _save_active_record()
    st.session_state.page = "history"


def _go_to_intro():
    _save_active_record()
    st.session_state.page = "intro"


def _go_to_workspace():
    _save_active_record()
    st.session_state.page = "quiz" if st.session_state.get("quiz") is not None else "setup"


def _open_history_quiz(quiz_id):
    record = st.session_state.quiz_history.get(quiz_id)
    if not record:
        return
    st.session_state.quiz = deepcopy(record["quiz"])
    st.session_state.active_quiz_id = quiz_id
    st.session_state.active_file_name = record.get("file_name")
    st.session_state.active_created_at = record.get("created_at")
    for key in (
        "mcq_states", "mcq_feedback", "mcq_errors", "essay_drafts",
        "essay_results", "essay_errors",
    ):
        st.session_state[key] = deepcopy(record.get(key, {}))
    st.session_state.page = "quiz"


def _delete_history_quiz(quiz_id):
    st.session_state.quiz_history.pop(quiz_id, None)
    if st.session_state.get("active_quiz_id") == quiz_id:
        st.session_state.quiz = None
        st.session_state.active_quiz_id = None
        st.session_state.mcq_states = {}
        st.session_state.mcq_feedback = {}
        st.session_state.mcq_errors = {}
        st.session_state.essay_drafts = {}
        st.session_state.essay_results = {}
        st.session_state.essay_errors = {}


def _record_answered_count(record):
    mcq_answered = sum(
        state.get("selected_answer_index") is not None
        for state in record.get("mcq_states", {}).values()
    )
    essay_answered = sum(
        isinstance(answer, str) and bool(answer.strip())
        for answer in record.get("essay_drafts", {}).values()
    )
    return mcq_answered + essay_answered


def _render_history():
    _render_header()
    records = list(st.session_state.quiz_history.items())
    records.reverse()
    title_column, count_column = st.columns([4, 1], vertical_alignment="center")
    with title_column:
        st.html(
            '<div class="history-intro"><span class="history-symbol">◷</span>'
            '<div><h1 style="margin:0">Lịch sử phiên</h1>'
            '<span class="history-meta">Xem lại các bài kiểm tra đã tạo trong phiên làm việc này.</span>'
            '</div></div>'
        )
        st.caption(
            "Lịch sử chỉ được lưu trong phiên làm việc hiện tại và sẽ mất khi tải lại trang "
            "hoặc bắt đầu phiên mới."
        )
    with count_column:
        st.caption(f"{len(records)} bài kiểm tra trong phiên này")
    if not records:
        with st.container(border=True, key="history-empty-card"):
            st.html(EMPTY_ART)
            st.subheader("Chưa có phiên làm việc nào")
            st.caption("Các bài kiểm tra bạn tạo trong phiên này sẽ xuất hiện tại đây.")
            st.button(
                "Tạo bài kiểm tra đầu tiên", type="primary", key="first-quiz-from-history",
                on_click=_go_to_workspace,
            )
        return
    for history_index, (quiz_id, record) in enumerate(records):
        quiz = record["quiz"]
        mcq_count = len(quiz.get("mcq_questions", []))
        essay_count = len(quiz.get("essay_questions", []))
        total = mcq_count + essay_count
        answered = min(_record_answered_count(record), total)
        with st.container(border=True, key=f"history-card-{history_index}"):
            details, mcq_stats, essay_stats, completion, actions = st.columns(
                [2.8, 1.05, 1.05, 2.15, 1.45], vertical_alignment="center")
            with details:
                file_icon, file_info = st.columns([.45, 2.35], vertical_alignment="center")
                with file_icon:
                    st.html('<span class="history-symbol">▤</span>')
                with file_info:
                    st.subheader(record.get("file_name") or "Không rõ tên tài liệu")
                    st.caption(record.get("created_at", "Không rõ thời gian"))
            with mcq_stats:
                st.markdown(f"**{mcq_count} câu**")
                st.caption("Trắc nghiệm")
            with essay_stats:
                st.markdown(f"**{essay_count} câu**")
                st.caption("Tự luận")
            with completion:
                st.markdown(f'<div class="history-progress-label">Đã trả lời {answered}/{total}</div>',
                            unsafe_allow_html=True)
                st.progress(answered / total if total else 0.0)
            with actions:
                st.button(
                    "Mở lại", key=f"history-open-{quiz_id}", type="primary",
                    use_container_width=True, on_click=_open_history_quiz, args=(quiz_id,),
                )
                st.button(
                    "Xóa", key=f"history-delete-{quiz_id}",
                    use_container_width=True, on_click=_delete_history_quiz, args=(quiz_id,),
                )


def _render_header():
    with st.container(key="app-header"):
        active_page = st.session_state.page
        active_workspace = active_page in {"setup", "quiz"}
        count = len(st.session_state.quiz_history)
        brand, navigation = st.columns([1.2, 1], vertical_alignment="center", gap="medium")
        with brand:
            safe_title = html.escape("AI Quiz Generator")
            st.markdown(
                f'<div class="brand-lockup"><span class="brand-mark">{BRAND_MARK}</span>'
                f'<span>{safe_title}</span><span class="workspace-chip">✦ Workspace</span></div>',
                unsafe_allow_html=True,
            )
        with navigation:
            intro_column, workspace_column, history_column = st.columns(
                [1.2, .85, 1.2], vertical_alignment="center", gap="small")
            with intro_column:
                st.button(
                    "AI Quiz Generator", key="nav-intro", icon=":material/auto_awesome:",
                    type="primary" if active_page == "intro" else "secondary",
                    use_container_width=True, on_click=_go_to_intro,
                )
            with workspace_column:
                st.button(
                    "Workspace", key="nav-workspace",
                    type="primary" if active_workspace else "secondary",
                    use_container_width=True, on_click=_go_to_workspace,
                )
            with history_column:
                st.button(
                    f"Lịch sử phiên · {count}", key="nav-history", icon=":material/schedule:",
                    type="primary" if active_page == "history" else "secondary",
                    use_container_width=True, on_click=_go_to_history,
                )


def _render_intro():
    _render_header()
    with st.container(key="intro-hero"):
        copy_column, art_column = st.columns([1.2, .9], vertical_alignment="center")
        with copy_column:
            st.html(
                '<div class="hero-copy"><span class="hero-badge">AI Quiz Generator</span>'
                '<h1>Biến tài liệu học tập thành bài kiểm tra thông minh</h1>'
                '<p>Tạo câu hỏi trắc nghiệm, tự luận và nhận phản hồi chi tiết với AI.</p></div>'
            )
            start_column, history_column = st.columns([1.35, 1])
            with start_column:
                st.button(
                    "Bắt đầu không gian AI", type="primary", key="continue-to-setup",
                    on_click=_continue_to_setup,
                )
            with history_column:
                st.button(
                    "Xem lịch sử phiên", key="intro-history",
                    on_click=_go_to_history,
                )
        with art_column:
            st.markdown(f'<div class="hero-art">{HERO_ART}</div>', unsafe_allow_html=True)

    feature_columns = st.columns(3, gap="medium")
    features = (
        ("✓", "violet", "Trắc nghiệm", "Tạo câu hỏi trắc nghiệm từ nội dung tài liệu."),
        ("✎", "blue", "Tự luận & phản hồi AI", "Đặt câu tự luận và nhận phản hồi từ Gemini."),
        ("⬡", "cyan", "Evidence Grounding", "Nhận dẫn chứng nguyên văn từ tài liệu nguồn."),
    )
    for column, (icon, accent, title, description) in zip(feature_columns, features):
        with column:
            with st.container(border=True, key=f"feature-{accent}"):
                safe_title = html.escape(title)
                safe_description = html.escape(description)
                st.markdown(
                    f'<div class="feature-row"><span class="feature-icon {accent}">{icon}</span>'
                    f'<span class="feature-text"><strong>{safe_title}</strong>'
                    f'<p>{safe_description}</p></span><span class="feature-arrow">›</span></div>',
                    unsafe_allow_html=True,
                )


def _render_setup_card():
    with st.container(border=True, key="setup-card"):
        st.subheader("Thiết lập bài kiểm tra")
        uploaded_file = st.file_uploader(
            "Tải tài liệu PDF hoặc TXT",
            max_upload_size=5,
            key="quiz_file",
            on_change=_capture_uploaded_file,
            help="Chọn tệp PDF hoặc TXT.",
        )
        if uploaded_file is not None:
            _remember_uploaded_file(uploaded_file)
        if st.session_state.uploaded_file_name:
            size_mb = len(st.session_state.uploaded_file_bytes or b"") / (1024 * 1024)
            st.success(
                f"Đã tải lên: {st.session_state.uploaded_file_name} · {size_mb:.2f} MB")
            st.button("Bỏ tệp", key="clear-upload", on_click=_clear_uploaded_file)
        if st.session_state.upload_error:
            st.error(st.session_state.upload_error)
        st.text_area(
            "Nội dung cần tập trung",
            max_chars=2000,
            height=88,
            placeholder="Chủ đề, chương, phạm vi...",
            value=st.session_state.requirements,
            key="requirements_widget",
            on_change=_save_requirement_input,
        )
        mcq_column, essay_column = st.columns(2)
        with mcq_column:
            st.markdown("**Trắc nghiệm**")
            st.caption(_mcq_model_label(st.session_state.get("quiz")))
            st.number_input(
                "Số câu trắc nghiệm", min_value=0, max_value=20,
                value=st.session_state.mcq_count, step=1,
                key="mcq_count_widget", on_change=_save_mcq_count_input,
            )
        with essay_column:
            st.markdown("**Tự luận**")
            st.caption("Gemini")
            st.number_input(
                "Số câu tự luận", min_value=0, max_value=10,
                value=st.session_state.essay_count, step=1,
                key="essay_count_widget", on_change=_save_essay_count_input,
            )
        st.caption(
            f"Tổng cộng: {st.session_state.mcq_count + st.session_state.essay_count} câu"
        )
        st.caption("Tối đa 20 câu trắc nghiệm và 10 câu tự luận")
        no_questions = st.session_state.mcq_count == 0 and st.session_state.essay_count == 0
        if no_questions:
            st.info("Chọn ít nhất một câu trắc nghiệm hoặc tự luận.")
        generate_clicked = st.button(
            "Tạo bài kiểm tra",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.uploaded_file_bytes is None or no_questions,
            key="generate_quiz",
        )
        if generate_clicked and st.session_state.uploaded_file_bytes is not None and not no_questions:
            with st.spinner("Đang đọc tài liệu và tạo câu hỏi…"):
                payload = _request_json(
                    "/quiz/generate",
                    data={
                        "mcq_count": int(st.session_state.mcq_count),
                        "essay_count": int(st.session_state.essay_count),
                        "requirements": st.session_state.requirements,
                    },
                    files={"file": (
                        st.session_state.uploaded_file_name,
                        st.session_state.uploaded_file_bytes,
                    )},
                    timeout=600,
                )
            if payload is not None:
                _new_quiz(payload)
                if st.session_state.page == "quiz":
                    st.rerun()


def _render_guide():
    with st.container(border=True, key="quiz-empty-state"):
        st.markdown(
            '<div class="empty-state">' + EMPTY_ART +
            '<h2>Sẵn sàng tạo bài kiểm tra!</h2>'
            '<p>Vui lòng tải tài liệu, thiết lập yêu cầu và chọn số lượng câu hỏi để bắt đầu.</p>'
            '<div class="empty-steps">'
            '<div class="empty-step"><span class="empty-step-number">1</span><span>Tải tài liệu PDF hoặc TXT.</span></div>'
            '<div class="empty-step"><span class="empty-step-number">2</span><span>Nhập yêu cầu hoặc nội dung mong muốn.</span></div>'
            '<div class="empty-step"><span class="empty-step-number">3</span><span>Chọn số câu trắc nghiệm và tự luận.</span></div>'
            '<div class="empty-step"><span class="empty-step-number">4</span><span>Nhấn nút Tạo bài kiểm tra.</span></div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )


def _render_setup_or_quiz():
    _render_header()
    with st.container(key="workspace-layout"):
        left, right = st.columns([0.9, 2.1], gap="large")
        with left:
            _render_setup_card()
        with right:
            if st.session_state.page == "quiz" and st.session_state.quiz is not None:
                _render_quiz(st.session_state.quiz)
            else:
                _render_guide()


_init_state()
if st.session_state.page == "intro":
    _render_intro()
elif st.session_state.page == "history":
    _render_history()
else:
    _render_setup_or_quiz()
