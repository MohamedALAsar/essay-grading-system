from typing import List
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
