import os

folders = ["backend", "ai_pipeline", "frontend", "uploaded_sheets"]
for folder in folders:
    os.makedirs(folder, exist_ok=True)

files = {
    "backend/config.py": '''from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    DATABASE_URL: str = "sqlite:///./essay_grading.db"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL_NAME: str = "qwen2.5:7b-instruct"
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"
    CONFIDENCE_THRESHOLD: float = 0.75
    API_BASE_URL: str = "http://localhost:8000"

    class Config:
        env_file = ".env"

settings = Settings()
''',

    "backend/models.py": '''from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, Float, Boolean, DateTime, ForeignKey, JSON
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(50), default="ta")  # "doctor" or "ta"

class Exam(Base):
    __tablename__ = "exams"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(255), nullable=False)
    course_name = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    questions = relationship("Question", back_populates="exam", cascade="all, delete-orphan")

class Question(Base):
    __tablename__ = "questions"
    id = Column(Integer, primary_key=True, index=True)
    exam_id = Column(Integer, ForeignKey("exams.id"), nullable=False)
    question_text = Column(Text, nullable=False)
    model_answer = Column(Text, nullable=False)
    max_score = Column(Float, nullable=False)
    rubric_weights = Column(JSON, nullable=False)
    language = Column(String(10), default="en")
    exam = relationship("Exam", back_populates="questions")
    submissions = relationship("Submission", back_populates="question", cascade="all, delete-orphan")

class Submission(Base):
    __tablename__ = "submissions"
    id = Column(Integer, primary_key=True, index=True)
    question_id = Column(Integer, ForeignKey("questions.id"), nullable=False)
    student_id = Column(String(100), nullable=False)
    student_name = Column(String(255), nullable=False)
    image_path = Column(String(500), nullable=True)
    status = Column(String(50), default="Pending")  # Pending, Processing, Done, Failed
    error_message = Column(Text, nullable=True)

    extracted_text = Column(Text, nullable=True)
    ocr_confidence = Column(Float, default=0.0)

    ai_score = Column(Float, nullable=True)
    final_score = Column(Float, nullable=True)
    criterion_breakdown = Column(JSON, nullable=True)
    feedback = Column(Text, nullable=True)

    needs_review = Column(Boolean, default=False)
    is_approved = Column(Boolean, default=False)
    reviewer_notes = Column(Text, nullable=True)
    reviewed_by = Column(String(100), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)
    submitted_at = Column(DateTime, default=datetime.utcnow)

    question = relationship("Question", back_populates="submissions")
''',

    "backend/database.py": '''from typing import Generator
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from backend.config import settings
from backend.models import Base, User

connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(settings.DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        if not db.query(User).first():
            db.add_all([
                User(username="doctor", password_hash="1234", role="doctor"),
                User(username="ta_admin", password_hash="1234", role="ta"),
            ])
            db.commit()
    finally:
        db.close()

def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
''',

    "backend/schemas.py": '''from typing import Optional, Dict, Any
from pydantic import BaseModel, Field

class LoginRequest(BaseModel):
    username: str
    password: str

class ExamCreate(BaseModel):
    title: str
    course_name: str

class RubricWeights(BaseModel):
    key_concepts: float = Field(..., ge=0.0, le=1.0)
    correctness: float = Field(..., ge=0.0, le=1.0)
    completeness: float = Field(..., ge=0.0, le=1.0)
    explanation: float = Field(..., ge=0.0, le=1.0)

class QuestionCreate(BaseModel):
    exam_id: int
    question_text: str
    model_answer: str
    max_score: float
    rubric_weights: RubricWeights
    language: str = "en"

class TextOnlyGradeRequest(BaseModel):
    question_id: int
    student_id: str
    student_name: str
    student_text: str

class ReviewUpdateRequest(BaseModel):
    final_score: float
    reviewer_notes: Optional[str] = None
    reviewer_username: str

class GradingCriterionResult(BaseModel):
    score: float
    max_score: float
    reason: str

class GradingEvaluationResult(BaseModel):
    key_concepts: GradingCriterionResult
    correctness: GradingCriterionResult
    completeness: GradingCriterionResult
    explanation: GradingCriterionResult
    total_score: float
    semantic_similarity: float
    confidence: float
    feedback: str
    needs_review: bool
''',

    "backend/main.py": '''import os
import io
import csv
from datetime import datetime
from typing import List, Optional
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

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
    user = db.query(User).filter(User.username == req.username, User.password_hash == req.password).first()
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return {"username": user.username, "role": user.role}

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
''',

    "ai_pipeline/image_processor.py": '''from typing import List
import cv2
import numpy as np

class ImagePreprocessor:
    """OpenCV Pipeline: Grayscale -> Denoise -> Contrast -> Deskew -> Threshold -> Line Segmentation."""

    def preprocess_and_segment_lines(self, image_path: str) -> List[np.ndarray]:
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Unable to load image at path: {image_path}")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        contrasted = clahe.apply(denoised)
        deskewed = self._deskew(contrasted)
        binary = cv2.adaptiveThreshold(deskewed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 8)
        return self._segment_lines(binary)

    @staticmethod
    def _deskew(gray: np.ndarray) -> np.ndarray:
        inverted = cv2.bitwise_not(gray)
        coords = np.column_stack(np.where(inverted > 0))
        if len(coords) == 0:
            return gray
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        if abs(angle) < 0.5:
            return gray
        (h, w) = gray.shape[:2]
        matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _segment_lines(binary_image: np.ndarray) -> List[np.ndarray]:
        """Horizontal projection profile line segmentation."""
        inverted = cv2.bitwise_not(binary_image)
        horizontal_sum = np.sum(inverted, axis=1)
        threshold = np.max(horizontal_sum) * 0.05 if np.max(horizontal_sum) > 0 else 0

        lines = []
        in_line = False
        start_y = 0
        for y, val in enumerate(horizontal_sum):
            if val > threshold and not in_line:
                in_line = True
                start_y = max(0, y - 4)
            elif val <= threshold and in_line:
                in_line = False
                end_y = min(binary_image.shape[0], y + 4)
                if end_y - start_y > 12:
                    lines.append(binary_image[start_y:end_y, :])
        if in_line:
            lines.append(binary_image[start_y:, :])

        return lines if lines else [binary_image]
''',

    "ai_pipeline/ocr_engine.py": '''from dataclasses import dataclass
from typing import List
import numpy as np

@dataclass
class OCRResult:
    text: str
    confidence: float
    language: str

class HybridOCREngine:
    def __init__(self) -> None:
        self._paddle_ar = None
        self._trocr_processor = None
        self._trocr_model = None

    def _init_paddle(self) -> None:
        if self._paddle_ar is None:
            from paddleocr import PaddleOCR
            self._paddle_ar = PaddleOCR(use_angle_cls=True, lang="ar", show_log=False)

    def _init_trocr(self) -> None:
        if self._trocr_model is None:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            model_name = "microsoft/trocr-base-handwritten"
            self._trocr_processor = TrOCRProcessor.from_pretrained(model_name)
            self._trocr_model = VisionEncoderDecoderModel.from_pretrained(model_name)

    def extract_text_from_lines(self, line_images: List[np.ndarray], language: str = "en") -> OCRResult:
        if language == "ar":
            return self._extract_lines_paddle(line_images)
        return self._extract_lines_trocr(line_images)

    def _extract_lines_paddle(self, line_images: List[np.ndarray]) -> OCRResult:
        self._init_paddle()
        all_lines, all_confs = [], []
        for img in line_images:
            results = self._paddle_ar.ocr(img, cls=True)
            if results and results[0]:
                for line in results[0]:
                    text_seg, score = line[1]
                    all_lines.append(text_seg)
                    all_confs.append(float(score))
        avg_conf = sum(all_confs) / len(all_confs) if all_confs else 0.0
        return OCRResult(text="\\n".join(all_lines), confidence=round(avg_conf, 4), language="ar")

    def _extract_lines_trocr(self, line_images: List[np.ndarray]) -> OCRResult:
        from PIL import Image
        import torch
        self._init_trocr()
        all_lines, all_confs = [], []
        for img in line_images:
            rgb_image = Image.fromarray(img).convert("RGB")
            pixel_values = self._trocr_processor(images=rgb_image, return_tensors="pt").pixel_values
            with torch.no_grad():
                outputs = self._trocr_model.generate(pixel_values, return_dict_in_generate=True, output_scores=True, max_new_tokens=128)
            text = self._trocr_processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0].strip()
            transition_scores = self._trocr_model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
            probs = torch.exp(transition_scores)
            conf = float(probs.mean().item()) if probs.numel() > 0 else 0.0
            if text:
                all_lines.append(text)
                all_confs.append(conf)
        avg_conf = sum(all_confs) / len(all_confs) if all_confs else 0.0
        return OCRResult(text="\\n".join(all_lines), confidence=round(avg_conf, 4), language="en")
''',

    "ai_pipeline/embeddings.py": '''import numpy as np
from FlagEmbedding import BGEM3FlagModel
from backend.config import settings

class SemanticSimilarityScorer:
    def __init__(self) -> None:
        self._model = None

    def _load_model(self) -> None:
        if self._model is None:
            self._model = BGEM3FlagModel(settings.EMBEDDING_MODEL_NAME, use_fp16=True)

    def compute_similarity(self, model_answer: str, student_answer: str) -> float:
        if not student_answer.strip():
            return 0.0
        self._load_model()
        embeddings = self._model.encode([model_answer, student_answer], batch_size=2, max_length=1024)["dense_vecs"]
        vec_a, vec_b = embeddings[0], embeddings[1]
        similarity = float(np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)))
        return round(max(0.0, min(1.0, similarity)), 4)
''',

    "ai_pipeline/grader.py": '''import json
import re
from typing import Dict
import requests
from backend.config import settings
from backend.schemas import GradingEvaluationResult, GradingCriterionResult
from ai_pipeline.embeddings import SemanticSimilarityScorer

class AutomatedEssayGrader:
    def __init__(self) -> None:
        self.similarity_scorer = SemanticSimilarityScorer()

    def grade(self, question_text: str, model_answer: str, student_answer: str, max_score: float, rubric_weights: Dict[str, float], ocr_confidence: float, language: str = "en") -> GradingEvaluationResult:
        if not student_answer.strip():
            return self._empty_submission_result(max_score, rubric_weights)

        semantic_sim = self.similarity_scorer.compute_similarity(model_answer, student_answer)
        max_kc = round(max_score * rubric_weights["key_concepts"], 2)
        max_corr = round(max_score * rubric_weights["correctness"], 2)
        max_comp = round(max_score * rubric_weights["completeness"], 2)
        max_exp = round(max_score * rubric_weights["explanation"], 2)

        prompt = self._build_prompt(question_text, model_answer, student_answer, max_kc, max_corr, max_comp, max_exp, semantic_sim, language)
        llm_output = self._call_ollama(prompt)
        parsed = self._parse_llm_json(llm_output)

        kc_score = min(max_kc, max(0.0, float(parsed["key_concepts"]["score"])))
        corr_score = min(max_corr, max(0.0, float(parsed["correctness"]["score"])))
        comp_score = min(max_comp, max(0.0, float(parsed["completeness"]["score"])))
        exp_score = min(max_exp, max(0.0, float(parsed["explanation"]["score"])))

        total_score = round(kc_score + corr_score + comp_score + exp_score, 2)
        llm_conf = float(parsed.get("confidence", 0.8))
        combined_confidence = round((llm_conf * 0.6) + (ocr_confidence * 0.25) + (semantic_sim * 0.15), 4)

        return GradingEvaluationResult(
            key_concepts=GradingCriterionResult(score=kc_score, max_score=max_kc, reason=parsed["key_concepts"]["reason"]),
            correctness=GradingCriterionResult(score=corr_score, max_score=max_corr, reason=parsed["correctness"]["reason"]),
            completeness=GradingCriterionResult(score=comp_score, max_score=max_comp, reason=parsed["completeness"]["reason"]),
            explanation=GradingCriterionResult(score=exp_score, max_score=max_exp, reason=parsed["explanation"]["reason"]),
            total_score=total_score,
            semantic_similarity=semantic_sim,
            confidence=combined_confidence,
            feedback=parsed.get("feedback", ""),
            needs_review=combined_confidence < settings.CONFIDENCE_THRESHOLD,
        )

    @staticmethod
    def _build_prompt(question_text: str, model_answer: str, student_answer: str, max_kc: float, max_corr: float, max_comp: float, max_exp: float, semantic_sim: float, language: str) -> str:
        return f"""You are an expert academic grader for short-answer and paragraph responses. Evaluate the student's answer strictly against the model answer and rubric.
Respond ONLY with valid JSON matching the exact schema below. Write all reasons and feedback clearly in English.

Question: {question_text}
Model Answer: {model_answer}
Student Answer ({language.upper()}): {student_answer}
Semantic Similarity Score (BGE-M3): {semantic_sim}

Rubric Maximum Scores:
- key_concepts: {max_kc}
- correctness: {max_corr}
- completeness: {max_comp}
- explanation: {max_exp}

Required JSON Output Format:
{{
  "key_concepts": {{"score": <float>, "reason": "<string>"}},
  "correctness": {{"score": <float>, "reason": "<string>"}},
  "completeness": {{"score": <float>, "reason": "<string>"}},
  "explanation": {{"score": <float>, "reason": "<string>"}},
  "confidence": <float between 0.0 and 1.0>,
  "feedback": "<clear academic summary of correct and missing points>"
}}"""

    @staticmethod
    def _call_ollama(prompt: str) -> str:
        url = f"{settings.OLLAMA_BASE_URL}/api/generate"
        payload = {"model": settings.LLM_MODEL_NAME, "prompt": prompt, "stream": False, "format": "json", "options": {"temperature": 0.1}}
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        return response.json().get("response", "{}")

    @staticmethod
    def _parse_llm_json(raw_text: str) -> dict:
        match = re.search(r"\\{.*\\}", raw_text, re.DOTALL)
        cleaned = match.group(0) if match else raw_text
        return json.loads(cleaned)

    @staticmethod
    def _empty_submission_result(max_score: float, rubric_weights: Dict[str, float]) -> GradingEvaluationResult:
        return GradingEvaluationResult(
            key_concepts=GradingCriterionResult(score=0.0, max_score=max_score * rubric_weights["key_concepts"], reason="No text detected."),
            correctness=GradingCriterionResult(score=0.0, max_score=max_score * rubric_weights["correctness"], reason="No text detected."),
            completeness=GradingCriterionResult(score=0.0, max_score=max_score * rubric_weights["completeness"], reason="No text detected."),
            explanation=GradingCriterionResult(score=0.0, max_score=max_score * rubric_weights["explanation"], reason="No text detected."),
            total_score=0.0,
            semantic_similarity=0.0,
            confidence=0.0,
            feedback="No handwritten text was detected in the uploaded answer sheet.",
            needs_review=True,
        )
''',

    "ai_pipeline/metrics.py": '''"""Evaluation Metrics for Supervisor Milestone Report: CER, WER, and Quadratic Weighted Kappa (QWK)."""
from typing import List
import numpy as np

def calculate_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate (Target: < 0.10 for English)."""
    ref, hyp = list(reference.strip()), list(hypothesis.strip())
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(float(dp[len(ref)][len(hyp)]) / len(ref), 4)

def calculate_qwk(human_scores: List[int], ai_scores: List[int], max_rating: int) -> float:
    """Quadratic Weighted Kappa (Target: > 0.60)."""
    y_true = np.asarray(human_scores, dtype=int)
    y_pred = np.asarray(ai_scores, dtype=int)
    n_ratings = max_rating + 1
    hist_true = np.bincount(y_true, minlength=n_ratings)
    hist_pred = np.bincount(y_pred, minlength=n_ratings)
    conf_mat = np.zeros((n_ratings, n_ratings))
    for t, p in zip(y_true, y_pred):
        conf_mat[t][p] += 1
    weights = np.zeros((n_ratings, n_ratings))
    for i in range(n_ratings):
        for j in range(n_ratings):
            weights[i][j] = ((i - j) ** 2) / ((n_ratings - 1) ** 2)
    expected = np.outer(hist_true, hist_pred) / len(y_true)
    denom = np.sum(weights * expected)
    return round(1.0 - (np.sum(weights * conf_mat) / denom), 4) if denom != 0 else 0.0
''',

    "frontend/app.py": '''import os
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
''',

    "requirements.txt": '''fastapi>=0.111.0
uvicorn>=0.30.0
python-multipart>=0.0.9
streamlit>=1.38.0
sqlalchemy>=2.0.30
pydantic>=2.7.0
pydantic-settings>=2.3.0
opencv-python-headless>=4.10.0
numpy>=1.26.4
Pillow>=10.3.0
paddlepaddle>=2.6.1
paddleocr>=2.7.3
transformers>=4.42.0
torch>=2.3.0
FlagEmbedding>=1.2.10
requests>=2.32.3
pandas>=2.2.2
plotly>=5.22.0
'''
}

for path, content in files.items():
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

print("Updated Full-Stack Project (FastAPI + AI Pipeline + Streamlit) generated successfully!")