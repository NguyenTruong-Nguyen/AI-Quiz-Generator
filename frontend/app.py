import json
import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Tạo câu hỏi ôn tập")
st.title("Tạo câu hỏi ôn tập từ tài liệu")


def call(path, **kwargs):
    try:
        response = requests.post(API + path, timeout=600, **kwargs)
    except requests.RequestException:
        st.error("Không kết nối được backend. Hãy kiểm tra server ở " + API)
        st.stop()
    if not response.ok:
        detail = "Backend trả về lỗi khi xử lý yêu cầu."
        if "json" in response.headers.get("content-type", ""):
            try:
                payload = response.json()
                if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
                    detail = payload["detail"]
            except (ValueError, TypeError):
                pass
        st.error(detail)
        st.stop()
    try:
        return response.json()
    except (ValueError, TypeError):
        st.error("Backend trả về dữ liệu không hợp lệ.")
        st.stop()


def _save_essay_answer(index):
    run_id = st.session_state.get("essay_run_id", 0)
    answer_key = f"essay-answer-{run_id}-{index}"
    drafts = st.session_state.get("essay_drafts", {})
    drafts[(run_id, index)] = st.session_state.get(answer_key, "")
    st.session_state.essay_drafts = drafts
    results = st.session_state.get("essay_results", {})
    results.pop(index, None)
    st.session_state.essay_results = results


def _save_active_essay_drafts():
    essay = st.session_state.get("essay")
    if not essay:
        return
    run_id = st.session_state.get("essay_run_id", 0)
    drafts = st.session_state.get("essay_drafts", {})
    for index in range(len(essay["questions"])):
        answer_key = f"essay-answer-{run_id}-{index}"
        if answer_key in st.session_state:
            drafts[(run_id, index)] = st.session_state[answer_key]
    st.session_state.essay_drafts = drafts


mode = st.radio("Loại bài tập", ["Trắc nghiệm", "Tự luận"], horizontal=True,
                on_change=_save_active_essay_drafts)
file = st.file_uploader("Tài liệu PDF hoặc TXT", type=["pdf", "txt"])
if "essay_run_id" not in st.session_state:
    st.session_state.essay_run_id = 0

if mode == "Trắc nghiệm":
    limit = st.slider("Số câu hỏi tối đa", 1, 20, 5)
    if st.button("Tạo câu hỏi", type="primary", disabled=file is None):
        with st.spinner("Đang đọc tài liệu và tạo câu hỏi"):
            st.session_state.quiz = call("/quiz", params={"limit": limit},
                                         files={"file": (file.name, file.getvalue())})
        st.session_state.pop("result", None)
    quiz = st.session_state.get("quiz")
    attempt = st.session_state.get("attempt", 0)
    if quiz:
        if quiz["mode"] == "demo":
            st.info("Chế độ demo: câu hỏi điền chỗ trống, chưa dùng mô hình fine-tune.")
        result = st.session_state.get("result")
        chosen = []
        for i, q in enumerate(quiz["questions"]):
            st.subheader(f"Câu {i + 1}")
            chosen.append(st.radio(
                q["question"], range(4), index=None, key=f"{quiz['id']}-{attempt}-{i}",
                format_func=lambda j, q=q: f"{'ABCD'[j]}. {q['options'][j]}",
                disabled=bool(result)))
            if q["warnings"]:
                st.warning("Cần xem lại: " + ", ".join(q["warnings"]))
            if result:
                r = result["results"][i]
                box = st.success if r["is_correct"] else st.error
                box(f"Đáp án đúng: {'ABCD'[r['correct']]}")
                st.write(r["explanation"])
                st.caption("Căn cứ: " + r["evidence"])
        if result:
            st.metric("Điểm", f"{result['score']}/{result['total']}")
            st.write(f"Đúng {result['score']}, sai hoặc bỏ trống {result['total'] - result['score']}.")
            if st.button("Làm lại"):
                st.session_state.attempt = attempt + 1
                st.session_state.pop("result")
                st.rerun()
            if st.button("Tạo quiz mới"):
                st.session_state.clear()
                st.rerun()
        elif st.button("Nộp bài"):
            st.session_state.result = call(f"/quiz/{quiz['id']}/grade",
                                           json={"answers": chosen})
            st.rerun()
else:
    count = st.slider("Số câu hỏi tự luận", 1, 10, 3)
    difficulty = st.selectbox("Độ khó", ["easy", "medium", "hard"])
    if st.button("Tạo đề tự luận", type="primary", disabled=file is None):
        with st.spinner("Gemini đang tạo câu hỏi"):
            generated_essay = call(
                "/essay/generate", params={"count": count, "difficulty": difficulty},
                files={"file": (file.name, file.getvalue())})
            st.session_state.essay = generated_essay
            st.session_state.essay_source = {"name": file.name, "content": file.getvalue()}
            st.session_state.essay_run_id += 1
            st.session_state.essay_drafts = {}
        st.session_state.pop("essay_results", None)
    essay = st.session_state.get("essay")
    if essay:
        results = st.session_state.get("essay_results", {})
        source = st.session_state.get("essay_source")
        for index, question in enumerate(essay["questions"]):
            st.subheader(f"Câu {index + 1}")
            st.write(question["question"])
            with st.expander("Đáp án tham khảo và ý chính"):
                st.write("**Đáp án tham khảo**")
                st.write(question["reference_answer"])
                st.write("**Bằng chứng nguồn đã xác minh**")
                for evidence in question["evidence"]:
                    st.success("Trích dẫn này đã được đối chiếu với văn bản trích xuất.")
                    st.caption("Nguồn: " + (evidence.get("source_filename") or "Tài liệu tải lên"))
                    locations = []
                    if evidence.get("page_number") is not None:
                        locations.append(f"Trang PDF {evidence['page_number']}")
                    if evidence.get("line_start") is not None:
                        locations.append(f"Dòng TXT {evidence['line_start']} - {evidence['line_end']}")
                    if evidence.get("paragraph_number") is not None:
                        locations.append(f"Đoạn {evidence['paragraph_number']}")
                    if locations:
                        st.caption("Vị trí: " + ", ".join(locations))
                    st.markdown("> " + evidence["quote"].replace("\n", "\n> "))
                st.write("**Ý chính cần đạt**")
                for point in question["key_points"]:
                    st.write(f"- {point}")
            answer_key = f"essay-answer-{st.session_state.essay_run_id}-{index}"
            if answer_key not in st.session_state:
                drafts = st.session_state.get("essay_drafts", {})
                st.session_state[answer_key] = drafts.get(
                    (st.session_state.essay_run_id, index), "")
            answer = st.text_area("Câu trả lời", key=answer_key, height=160,
                                  on_change=_save_essay_answer, args=(index,))
            if st.button("Đánh giá câu trả lời", key=f"grade-essay-{index}"):
                with st.spinner("Gemini đang đánh giá nội dung"):
                    graded = call("/essay/grade", data={
                        "question": question["question"], "answer": answer,
                        "reference_answer": question["reference_answer"],
                        "key_points": json.dumps(question["key_points"], ensure_ascii=True)},
                        files={"file": (source["name"], source["content"])})
                    results[index] = {"answer": answer, "response": graded}
                    st.session_state.essay_results = results
                st.rerun()
            grade_record = results.get(index)
            if grade_record and grade_record["answer"] == answer:
                result = grade_record["response"]
                status_views = {
                    "correct": (st.success, "Đúng và đầy đủ"),
                    "partially_correct": (st.warning, "Đúng nhưng còn thiếu hoặc chưa chính xác"),
                    "incorrect": (st.error, "Chưa đúng"),
                }
                render_status, status_label = status_views[result["status"]]
                render_status(status_label)
                st.write("**Ý đã trả lời đúng:** " + ("; ".join(result["correct_content"]) or "Chưa xác nhận được ý đúng."))
                st.write("**Còn thiếu hoặc chưa chính xác:** " + ("; ".join(result["missing_or_incorrect"]) or "None."))
                st.write("**Đáp án tham khảo:** " + result["reference_answer"])
                st.write("**Nhận xét:** " + result["feedback"])
                if result["suggestions"]:
                    st.write("**Gợi ý cải thiện:** " + "; ".join(result["suggestions"]))
                if result["evidence"]:
                    st.write("**Dẫn chứng từ tài liệu:**")
                    for evidence in result["evidence"]:
                        location = []
                        if evidence.get("page_number") is not None:
                            location.append(f"trang {evidence['page_number']}")
                        if evidence.get("line_start") is not None:
                            location.append(f"dòng {evidence['line_start']} - {evidence['line_end']}")
                        if evidence.get("paragraph_number") is not None:
                            location.append(f"Đoạn {evidence['paragraph_number']}")
                        st.markdown("> " + evidence["quote"].replace("\n", "\n> "))
                        if location:
                            st.caption("Vị trí: " + ", ".join(location))
