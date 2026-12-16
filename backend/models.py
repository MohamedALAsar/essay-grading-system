from datetime import datetime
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
