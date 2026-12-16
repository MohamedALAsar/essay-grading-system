import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests
import streamlit as st
import pandas as pd
import plotly.express as px

from backend.config import settings

API_URL = settings.API_BASE_URL
st.set_page_config(page_title="AI Automated Essay Grading System", page_icon="📝", layout="wide")

if "user" not in st.session_state:
    st.session_state.user = None

def render_login() -> None:
    st.title("AI-Based Automated Essay Grading System")
    st.subheader("Faculty & Teaching Assistant Portal")
    with st.form("login_form"):
        username = st.text_input("Username", placeholder="doctor or ta_admin")
        password = st.text_input("Password", type="password", placeholder="1234")
        if st.form_submit_button("Sign In"):
            try:
                res = requests.post(f"{API_URL}/auth/login", json={"username": username, "password": password})
                if res.status_code == 200:
                    st.session_state.user = res.json()
                    st.rerun()
                else:
                    st.error("Invalid credentials. Try doctor / 1234 or ta_admin / 1234.")
            except Exception as e:
                st.error(f"Cannot connect to FastAPI Backend at {API_URL}. Error: {e}")

def render_exam_setup() -> None:
    st.header("1. Exam & Grading Rubric Configuration")
    with st.form("create_exam_form"):
        col1, col2 = st.columns(2)
        title = col1.text_input("Exam Title", placeholder="Midterm Exam - Artificial Intelligence")
        course = col2.text_input("Course Code", placeholder="CS401")
        if st.form_submit_button("Create Exam") and title and course:
            res = requests.post(f"{API_URL}/exams", json={"title": title, "course_name": course})
            if res.status_code == 200:
                st.success("Exam created successfully!")

    st.divider()
    exams = requests.get(f"{API_URL}/exams").json()
    if not exams:
        st.info("Create an exam first to add questions.")
        return

    exam_map = {f"Exam #{e['id']} - {e['title']} ({e['course_name']})": e["id"] for e in exams}
    with st.form("add_q_form"):
        selected_exam = st.selectbox("Select Exam", list(exam_map.keys()))
        lang = st.selectbox("Primary Language", ["en", "ar"], format_func=lambda x: "English (Primary)" if x == "en" else "Arabic (Secondary)")
        q_text = st.text_area("Question Text (Short Answer / Paragraph)")
        m_ans = st.text_area("Model Answer")
        max_sc = st.number_input("Max Score", 1.0, 100.0, 10.0, 0.5)

        st.markdown("**Rubric Weights (Must sum to 1.0):**")
        c1, c2, c3, c4 = st.columns(4)
        w_kc = c1.number_input("Key Concepts", 0.0, 1.0, 0.4, 0.05)
        w_co = c2.number_input("Correctness", 0.0, 1.0, 0.3, 0.05)
        w_cm = c3.number_input("Completeness", 0.0, 1.0, 0.2, 0.05)
        w_ex = c4.number_input("Explanation", 0.0, 1.0, 0.1, 0.05)

        if st.form_submit_button("Save Question & Rubric"):
            payload = {
                "exam_id": exam_map[selected_exam],
                "question_text": q_text,
                "model_answer": m_ans,
                "max_score": max_sc,
                "rubric_weights": {"key_concepts": w_kc, "correctness": w_co, "completeness": w_cm, "explanation": w_ex},
                "language": lang,
            }
            res = requests.post(f"{API_URL}/questions", json=payload)
            if res.status_code == 200:
                st.success("Question and rubric saved!")
            else:
                st.error(res.json().get("detail", "Error saving question."))

def render_upload_and_status() -> None:
    st.header("2. Answer Sheet Upload & Processing Monitor")
    questions = requests.get(f"{API_URL}/questions").json()
    if not questions:
        st.warning("No questions available.")
        return
    q_map = {f"Q#{q['id']}: {q['question_text'][:50]}... (Max: {q['max_score']})": q["id"] for q in questions}

    tab1, tab2 = st.tabs(["Handwritten Image Upload (Full Pipeline)", "Text-Only Grading (Stage-1 Validation)"])
    with tab1:
        selected_q = st.selectbox("Select Question", list(q_map.keys()), key="img_q")
        c1, c2, c3 = st.columns(3)
        s_id = c1.text_input("Student ID", placeholder="2023001")
        s_name = c2.text_input("Student Name", placeholder="John Doe")
        threshold = c3.slider("Review Confidence Threshold", 0.50, 0.95, 0.75, 0.05)
        files = st.file_uploader("Upload Handwritten Sheets (PNG/JPG)", type=["png", "jpg", "jpeg"], accept_multiple_files=True)

        if st.button("Submit for Automated Grading", type="primary") and files and s_id and s_name:
            for f in files:
                res = requests.post(
                    f"{API_URL}/submissions/upload",
                    data={"question_id": q_map[selected_q], "student_id": s_id, "student_name": s_name, "threshold": threshold},
                    files={"file": (f.name, f.getvalue(), f.type)},
                )
                if res.status_code == 200:
                    st.success(f"Uploaded {f.name} -> Submission #{res.json()['submission_id']} queued ({res.json()['status']}).")

    with tab2:
        selected_q_txt = st.selectbox("Select Question", list(q_map.keys()), key="txt_q")
        c1, c2 = st.columns(2)
        s_id_t = c1.text_input("Student ID", key="sid_t")
        s_name_t = c2.text_input("Student Name", key="sname_t")
        s_text = st.text_area("Typed Student Answer (Bypass OCR)")
        if st.button("Grade Text Answer") and s_id_t and s_name_t and s_text:
            res = requests.post(f"{API_URL}/submissions/grade-text", json={"question_id": q_map[selected_q_txt], "student_id": s_id_t, "student_name": s_name_t, "student_text": s_text})
            if res.status_code == 200:
                st.success(f"Submission #{res.json()['submission_id']} queued for LLM grading!")

    st.divider()
    col_h, col_b = st.columns([4, 1])
    col_h.subheader("Live Processing Queue")
    if col_b.button("Refresh Status"):
        st.rerun()

    subs = requests.get(f"{API_URL}/submissions").json()
    if subs:
        df_status = pd.DataFrame([
            {
                "ID": s["id"],
                "Student": f"{s['student_name']} ({s['student_id']})",
                "Status": s["status"],
                "OCR Conf": f"{s['ocr_confidence']*100:.1f}%",
                "AI Score": s["ai_score"],
                "Final Score": s["final_score"],
                "Needs Review": "Yes" if s["needs_review"] else "No",
            }
            for s in subs
        ])
        st.dataframe(df_status, use_container_width=True)

def render_human_review() -> None:
    st.header("3. Human-in-the-Loop Review Dashboard")
    filter_pending = st.checkbox("Show Only 'Needs Review' Submissions", value=True)
    subs = requests.get(f"{API_URL}/submissions", params={"needs_review_only": filter_pending}).json()
    questions = {q["id"]: q for q in requests.get(f"{API_URL}/questions").json()}

    if not subs:
        st.success("No submissions matching the filter criteria.")
        return

    sub_options = {f"Submission #{s['id']} - {s['student_name']} ({s['student_id']}) | AI Score: {s['ai_score']}": s for s in subs}
    selected_label = st.selectbox("Select Submission to Review", list(sub_options.keys()))
    sub = sub_options[selected_label]
    q = questions.get(sub["question_id"], {})

    col_img, col_info = st.columns([1, 1.3])
    with col_img:
        st.subheader("Original Answer Sheet")
        if sub.get("image_path") and os.path.exists(sub["image_path"]):
            st.image(sub["image_path"], use_container_width=True)
        else:
            st.info("Text-only submission (no image attached).")
        st.metric("OCR Confidence", f"{sub['ocr_confidence']*100:.1f}%")

    with col_info:
        st.subheader(f"Student: {sub['student_name']} (ID: {sub['student_id']})")
        st.markdown(f"**Question:** {q.get('question_text', '')}")
        st.markdown(f"**Model Answer:** {q.get('model_answer', '')}")
        st.text_area("Extracted Text (OCR)", value=sub.get("extracted_text") or "", height=110, disabled=True)

        bd = sub.get("criterion_breakdown") or {}
        if bd:
            st.dataframe(pd.DataFrame([
                {"Criterion": "Key Concepts", "Score": bd["key_concepts"]["score"], "Max": bd["key_concepts"]["max_score"], "Reason": bd["key_concepts"]["reason"]},
                {"Criterion": "Correctness", "Score": bd["correctness"]["score"], "Max": bd["correctness"]["max_score"], "Reason": bd["correctness"]["reason"]},
                {"Criterion": "Completeness", "Score": bd["completeness"]["score"], "Max": bd["completeness"]["max_score"], "Reason": bd["completeness"]["reason"]},
                {"Criterion": "Explanation", "Score": bd["explanation"]["score"], "Max": bd["explanation"]["max_score"], "Reason": bd["explanation"]["reason"]},
            ]), use_container_width=True)

        if sub.get("reviewed_by"):
            st.caption(f"Last reviewed by **{sub['reviewed_by']}** at {sub['reviewed_at']}")

        with st.form("review_form"):
            new_score = st.number_input("Final Approved Score", 0.0, float(q.get("max_score", 100.0)), float(sub["final_score"] or 0.0), 0.25)
            notes = st.text_area("Reviewer Notes", value=sub.get("reviewer_notes") or "")
            if st.form_submit_button("Approve & Save Final Grade"):
                res = requests.post(
                    f"{API_URL}/submissions/{sub['id']}/approve",
                    json={"final_score": new_score, "reviewer_notes": notes, "reviewer_username": st.session_state.user["username"]},
                )
                if res.status_code == 200:
                    st.success("Grade approved and audit log updated!")
                    st.rerun()

def render_analytics() -> None:
    st.header("4. Analytics, Reports & Data Export")
    subs = requests.get(f"{API_URL}/submissions").json()
    if not subs:
        st.info("No submissions available yet.")
        return

    df = pd.DataFrame([
        {
            "Student": s["student_name"],
            "AI Score": s["ai_score"],
            "Final Score": s["final_score"],
            "OCR Confidence": s["ocr_confidence"],
            "Status": "Approved" if s["is_approved"] else "Needs Review",
        }
        for s in subs if s["status"] == "Done"
    ])

    if not df.empty:
        c1, c2, c3 = st.columns(3)
        c1.metric("Completed Submissions", len(df))
        c2.metric("Mean Final Score", f"{df['Final Score'].mean():.2f}")
        c3.metric("Mean OCR Confidence", f"{df['OCR Confidence'].mean()*100:.1f}%")

        st.plotly_chart(px.histogram(df, x="Final Score", nbins=10, title="Final Score Distribution"), use_container_width=True)
        st.plotly_chart(px.pie(df, names="Status", title="Approval & Review Breakdown"), use_container_width=True)

    st.divider()
    csv_res = requests.get(f"{API_URL}/export/csv")
    if csv_res.status_code == 200:
        st.download_button("Export All Results (CSV)", data=csv_res.content, file_name="grading_results.csv", mime="text/csv")

def main() -> None:
    if not st.session_state.user:
        render_login()
        return

    st.sidebar.title("Control Panel")
    st.sidebar.write(f"Logged in as: **{st.session_state.user['username']}** ({st.session_state.user['role'].upper()})")
    if st.sidebar.button("Logout"):
        st.session_state.user = None
        st.rerun()

    page = st.sidebar.radio("Modules", [
        "1. Exam & Rubric Setup",
        "2. Upload & Processing Monitor",
        "3. Human Review Dashboard",
        "4. Analytics & CSV Export",
    ])
    if page == "1. Exam & Rubric Setup":
        render_exam_setup()
    elif page == "2. Upload & Processing Monitor":
        render_upload_and_status()
    elif page == "3. Human Review Dashboard":
        render_human_review()
    elif page == "4. Analytics & CSV Export":
        render_analytics()

if __name__ == "__main__":
    main()
