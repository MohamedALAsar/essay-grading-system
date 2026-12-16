import os
import io
import csv
from datetime import datetime
from typing import List, Optional
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from backend.security import verify_password

from backend.database import init_db, get_db, SessionLocal
from backend.models import User, Exam, Question, Submission
from backend.schemas import LoginRequest, ExamCreate, QuestionCreate, TextOnlyGradeRequest, ReviewUpdateRequest
from backend.config import settings
from ai_pipeline.image_processor import ImagePreprocessor
from ai_pipeline.ocr_engine import HybridOCREngine
from ai_pipeline.grader import AutomatedEssayGrader

app = FastAPI(title="AI Automated Essay Grading API", version="1.0.0")
UPLOAD_DIR = "uploaded_sheets"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.on_event("startup")
def on_startup():
    init_db()

def run_grading_pipeline(submission_id: int, confidence_threshold: float = settings.CONFIDENCE_THRESHOLD):
    db = SessionLocal()
    try:
        sub = db.query(Submission).filter(Submission.id == submission_id).first()
        if not sub:
            return
        sub.status = "Processing"
        db.commit()

        question = db.query(Question).filter(Question.id == sub.question_id).first()
        grader = AutomatedEssayGrader()

        if sub.image_path:
            preprocessor = ImagePreprocessor()
            ocr_engine = HybridOCREngine()
            line_images = preprocessor.preprocess_and_segment_lines(sub.image_path)
            ocr_result = ocr_engine.extract_text_from_lines(line_images, language=question.language)
            sub.extracted_text = ocr_result.text
            sub.ocr_confidence = ocr_result.confidence
        else:
            sub.ocr_confidence = 1.0

        evaluation = grader.grade(
            question_text=question.question_text,
            model_answer=question.model_answer,
            student_answer=sub.extracted_text or "",
            max_score=question.max_score,
            rubric_weights=question.rubric_weights,
            ocr_confidence=sub.ocr_confidence,
            language=question.language,
        )

        needs_review = (
            evaluation.confidence < confidence_threshold
            or sub.ocr_confidence < confidence_threshold
        )

        sub.ai_score = evaluation.total_score
        sub.final_score = evaluation.total_score
        sub.criterion_breakdown = evaluation.model_dump()
        sub.feedback = evaluation.feedback
        sub.needs_review = needs_review
        sub.is_approved = not needs_review
        sub.status = "Done"
        db.commit()
    except Exception as exc:
        sub = db.query(Submission).filter(Submission.id == submission_id).first()
        if sub:
            sub.status = "Failed"
            sub.error_message = str(exc)
            db.commit()
    finally:
        db.close()

@app.post("/auth/login")
def login(req: LoginRequest, db: Session = Depends(get_db)):

    user = db.query(User).filter(
        User.username == req.username
    ).first()

    if not user or not verify_password(
        req.password, user.password_hash
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid username or password"
        )

    return {
        "username": user.username,
        "role": user.role
    }

@app.post("/exams")
def create_exam(exam: ExamCreate, db: Session = Depends(get_db)):
    new_exam = Exam(title=exam.title, course_name=exam.course_name)
    db.add(new_exam)
    db.commit()
    db.refresh(new_exam)
    return new_exam

@app.get("/exams")
def list_exams(db: Session = Depends(get_db)):
    return db.query(Exam).all()

@app.post("/questions")
def add_question(q: QuestionCreate, db: Session = Depends(get_db)):
    total_w = round(q.rubric_weights.key_concepts + q.rubric_weights.correctness + q.rubric_weights.completeness + q.rubric_weights.explanation, 2)
    if total_w != 1.0:
        raise HTTPException(status_code=400, detail="Rubric weights must sum to 1.0")
    new_q = Question(
        exam_id=q.exam_id,
        question_text=q.question_text,
        model_answer=q.model_answer,
        max_score=q.max_score,
        rubric_weights=q.rubric_weights.model_dump(),
        language=q.language,
    )
    db.add(new_q)
    db.commit()
    db.refresh(new_q)
    return new_q

@app.get("/questions")
def list_questions(db: Session = Depends(get_db)):
    return db.query(Question).all()

@app.post("/submissions/upload")
async def upload_submission(
    background_tasks: BackgroundTasks,
    question_id: int = Form(...),
    student_id: str = Form(...),
    student_name: str = Form(...),
    threshold: float = Form(settings.CONFIDENCE_THRESHOLD),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if file.content_type not in ["image/png", "image/jpeg", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Only PNG and JPEG images are supported.")
    file_path = os.path.join(UPLOAD_DIR, f"{student_id}_{datetime.utcnow().timestamp()}_{file.filename}")
    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File size exceeds 10MB limit.")
    with open(file_path, "wb") as f:
        f.write(content)

    sub = Submission(
        question_id=question_id,
        student_id=student_id,
        student_name=student_name,
        image_path=file_path,
        status="Pending",
    )
    db.add(sub)
    db.commit()
    db.refresh(sub)

    background_tasks.add_task(run_grading_pipeline, sub.id, threshold)
    return {"submission_id": sub.id, "status": sub.status}

@app.post("/submissions/grade-text")
def grade_text_only(req: TextOnlyGradeRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """Stage-1 Testing Endpoint: Grade typed text directly without OCR."""
    sub = Submission(
        question_id=req.question_id,
        student_id=req.student_id,
        student_name=req.student_name,
        extracted_text=req.student_text,
        status="Pending",
    )
    db.add(sub)
    db.commit()
    db.refresh(sub)
    background_tasks.add_task(run_grading_pipeline, sub.id, settings.CONFIDENCE_THRESHOLD)
    return {"submission_id": sub.id, "status": sub.status}

@app.get("/submissions")
def list_submissions(needs_review_only: bool = False, db: Session = Depends(get_db)):
    query = db.query(Submission)
    if needs_review_only:
        query = query.filter(Submission.needs_review.is_(True), Submission.is_approved.is_(False))
    return query.order_by(Submission.id.desc()).all()

@app.post("/submissions/{submission_id}/approve")
def approve_submission(submission_id: int, req: ReviewUpdateRequest, db: Session = Depends(get_db)):
    sub = db.query(Submission).filter(Submission.id == submission_id).first()
    if not sub:
        raise HTTPException(status_code=404, detail="Submission not found")
    sub.final_score = req.final_score
    sub.reviewer_notes = req.reviewer_notes
    sub.reviewed_by = req.reviewer_username
    sub.reviewed_at = datetime.utcnow()
    sub.is_approved = True
    sub.needs_review = False
    db.commit()
    return {"message": "Submission approved", "final_score": sub.final_score}

@app.get("/export/csv")
def export_results_csv(db: Session = Depends(get_db)):
    submissions = db.query(Submission).all()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Student ID", "Student Name", "Question ID", "Status", "OCR Confidence", "AI Score", "Final Score", "Approved", "Reviewed By", "Reviewed At"])
    for s in submissions:
        writer.writerow([s.id, s.student_id, s.student_name, s.question_id, s.status, s.ocr_confidence, s.ai_score, s.final_score, s.is_approved, s.reviewed_by, s.reviewed_at])
    output.seek(0)
    return StreamingResponse(iter([output.getvalue()]), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=grading_results.csv"})
