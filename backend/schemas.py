from typing import Optional, Dict, Any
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
