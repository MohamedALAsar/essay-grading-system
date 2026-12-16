import json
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
        response = requests.post(url, json=payload, timeout=600)
        response.raise_for_status()
        return response.json().get("response", "{}")

    @staticmethod
    def _parse_llm_json(raw_text: str) -> dict:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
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
