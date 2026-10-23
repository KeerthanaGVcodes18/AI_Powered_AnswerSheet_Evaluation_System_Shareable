import os
import shutil
import logging
from typing import Tuple
import numpy as np
import pytesseract
from pytesseract import Output

logger = logging.getLogger(__name__)

# Auto-detect Tesseract executable on Windows or system PATH
TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"C:\Users\AppData\Local\Tesseract-OCR\tesseract.exe",
]

def _configure_tesseract():
    """Configure pytesseract cmd path if not already in system PATH."""
    if shutil.which("tesseract"):
        return True
    
    for path in TESSERACT_PATHS:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return True
            
    return False

# Initialize configuration
_tesseract_available = _configure_tesseract()


def is_tesseract_available() -> bool:
    """Check if Tesseract binary is available on the system."""
    global _tesseract_available
    if not _tesseract_available:
        _tesseract_available = _configure_tesseract()
    return _tesseract_available


def extract_text_tesseract(image: np.ndarray) -> Tuple[str, float, bool]:
    """
    Extract text from an image using Tesseract OCR.
    Returns:
      (extracted_text, average_confidence [0.0 to 1.0], success_flag)
    """
    if not is_tesseract_available():
        logger.debug("Tesseract binary not found on this system. Falling back to alternative OCR.")
        return "", 0.0, False

    try:
        # Use page segmentation mode 3 (fully automatic page segmentation)
        config = "--oem 3 --psm 3"
        data = pytesseract.image_to_data(image, config=config, output_type=Output.DICT)
        
        words = []
        confidences = []
        
        for i, text in enumerate(data['text']):
            cleaned = text.strip()
            conf = float(data['conf'][i])
            if cleaned and conf > 0:
                words.append(cleaned)
                confidences.append(conf)
                
        extracted_text = " ".join(words)
        avg_confidence = (sum(confidences) / len(confidences) / 100.0) if confidences else 0.0
        
        return extracted_text, avg_confidence, True
    except Exception as e:
        logger.warning(f"Tesseract OCR extraction failed: {e}")
        return "", 0.0, False
