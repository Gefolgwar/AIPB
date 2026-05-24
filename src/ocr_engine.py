import cv2
import numpy as np
from typing import List, Optional

class OcrEngine:
    def __init__(self):
        # Character vocabulary allowed for numerical OCR, including prefixes
        self.vocab = [
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            ".", ",", "$", "K", "M",
            "P", "O", "T", ":",
            "H", "e", "r", "o"
        ]

        # Try to initialize PaddleOCR if installed, otherwise log warning
        self.paddle_ocr = None
        try:
            from paddleocr import PaddleOCR
            self.paddle_ocr = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
            print("Successfully initialized PaddleOCR with vocabulary restriction.")
        except Exception:
            print("Warning: PaddleOCR not found. Using high-speed robust template matching OCR engine.")

        # Generate character templates for fallback
        self.templates = {}
        self.generate_templates()

    def generate_templates(self):
        """Generates standard tightly-cropped binary templates for all vocabulary characters."""
        for char in self.vocab:
            # Create a 30x20 black image
            tpl = np.zeros((30, 20), dtype=np.uint8)
            # Draw white character using FONT_HERSHEY_SIMPLEX
            cv2.putText(tpl, char, (2, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA)

            # Find tight bounding box of white pixels
            coords = cv2.findNonZero(tpl)
            if coords is not None:
                x, y, w, h = cv2.boundingRect(coords)
                char_crop = tpl[y:y+h, x:x+w]
                # Resize to standard template size
                char_crop = cv2.resize(char_crop, (12, 16))
                self.templates[char] = char_crop
            else:
                self.templates[char] = cv2.resize(tpl, (12, 16))

    def preprocess_image(self, img: np.ndarray) -> np.ndarray:
        """Preprocesses numerical ROIs with binarization to produce crisp black/white masks."""
        if img is None or img.size == 0:
            return img

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Apply binarization/thresholding
        # Since text is bright (white/yellow) and background is dark (felt green/dark gray),
        # we can use binary thresholding
        _, thresh = cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY)

        return thresh

    def parse_text(self, roi_img: np.ndarray) -> str:
        """
        Parses financial/numeric data from a cropped ROI image.
        Returns the parsed string (e.g. '$150', '$970', 'POT: $45').
        """
        if roi_img is None or roi_img.size == 0:
            return ""

        # --- 1. Attempt to run PaddleOCR if available ---
        if self.paddle_ocr is not None:
            try:
                # PaddleOCR requires BGR image
                result = self.paddle_ocr.ocr(roi_img, cls=False)
                if result and result[0]:
                    text = "".join([line[1][0] for line in result[0]])
                    # Filter characters using vocabulary
                    filtered_text = "".join([c for c in text if c in self.vocab or c.upper() in ["P", "O", "T", ":", " "]])
                    return filtered_text.strip()
            except Exception:
                pass

        # --- 2. Fall back to robust template matching OCR ---
        # Get binarized mask
        thresh = self.preprocess_image(roi_img)

        # Find connected components or contours to isolate individual characters
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        char_rects = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            # Filter noise
            if w >= 2 and h >= 5:
                char_rects.append((x, y, w, h))

        if not char_rects:
            return ""

        # Sort character bounding boxes from left to right
        char_rects = sorted(char_rects, key=lambda rect: rect[0])

        parsed_chars = []
        for x, y, w, h in char_rects:
            # Crop character
            char_crop = thresh[y:y+h, x:x+w]
            # Resize to standard size matching our templates
            char_crop = cv2.resize(char_crop, (12, 16))

            # Match against vocabulary templates
            best_char = ""
            best_score = -1.0

            for char, template in self.templates.items():
                res = cv2.matchTemplate(char_crop, template, cv2.TM_CCORR_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(res)
                if max_val > best_score:
                    best_score = max_val
                    best_char = char

            if best_score > 0.4:
                parsed_chars.append(best_char)

        result_str = "".join(parsed_chars)
        return result_str
