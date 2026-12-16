from dataclasses import dataclass
from typing import List
import numpy as np

@dataclass
class OCRResult:
    text: str
    confidence: float
    language: str

class HybridOCREngine:
    def __init__(self) -> None:
        self._easyocr_ar = None
        self._trocr_processor = None
        self._trocr_model = None

    def _init_easyocr(self) -> None:
        if self._easyocr_ar is None:
            import easyocr
            self._easyocr_ar = easyocr.Reader(["ar", "en"], gpu=False)

    def _init_trocr(self) -> None:
        if self._trocr_model is None:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            model_name = "microsoft/trocr-base-handwritten"
            self._trocr_processor = TrOCRProcessor.from_pretrained(model_name)
            self._trocr_model = VisionEncoderDecoderModel.from_pretrained(model_name)

    def extract_text_from_lines(self, line_images: List[np.ndarray], language: str = "en") -> OCRResult:
        if language == "ar":
            return self._extract_lines_easyocr(line_images)
        return self._extract_lines_trocr(line_images)

    def _extract_lines_easyocr(self, line_images: List[np.ndarray]) -> OCRResult:
        self._init_easyocr()
        all_lines, all_confs = [], []
        for img in line_images:
            results = self._easyocr_ar.readtext(img)
            for (_, text_seg, score) in results:
                all_lines.append(text_seg)
                all_confs.append(float(score))
        avg_conf = sum(all_confs) / len(all_confs) if all_confs else 0.0
        return OCRResult(text="\n".join(all_lines), confidence=round(avg_conf, 4), language="ar")

    def _extract_lines_trocr(self, line_images: List[np.ndarray]) -> OCRResult:
        from PIL import Image
        import torch
        self._init_trocr()
        all_lines, all_confs = [], []
        for img in line_images:
            rgb_image = Image.fromarray(img).convert("RGB")
            pixel_values = self._trocr_processor(images=rgb_image, return_tensors="pt").pixel_values
            with torch.no_grad():
                outputs = self._trocr_model.generate(
                    pixel_values, return_dict_in_generate=True, output_scores=True, max_new_tokens=128
                )
            text = self._trocr_processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0].strip()
            transition_scores = self._trocr_model.compute_transition_scores(
                outputs.sequences, outputs.scores, normalize_logits=True
            )
            probs = torch.exp(transition_scores)
            conf = float(probs.mean().item()) if probs.numel() > 0 else 0.0
            if text:
                all_lines.append(text)
                all_confs.append(conf)
        avg_conf = sum(all_confs) / len(all_confs) if all_confs else 0.0
        return OCRResult(text="\n".join(all_lines), confidence=round(avg_conf, 4), language="en")