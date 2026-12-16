from difflib import SequenceMatcher

class SemanticSimilarityScorer:
    def compute_similarity(self, model_answer: str, student_answer: str) -> float:
        if not model_answer or not student_answer:
            return 0.0
        ratio = SequenceMatcher(None, model_answer.lower().strip(), student_answer.lower().strip()).ratio()
        return round(ratio, 4)

    def score(self, model_answer: str, student_answer: str) -> float:
        return self.compute_similarity(model_answer, student_answer)