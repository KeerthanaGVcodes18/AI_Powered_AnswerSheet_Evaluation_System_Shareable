import logging
import threading
from typing import Tuple, Optional
import numpy as np

logger = logging.getLogger(__name__)

# Global singleton EasyOCR reader instance and thread safety lock
_easyocr_reader = None
_easyocr_init_failed = False
_easyocr_lock = threading.Lock()


def get_easyocr_reader():
    """
    Get or lazily initialize the singleton EasyOCR Reader.
    Loads once into memory and reuses across all student evaluations.
    Thread-safe initialization.
    """
    global _easyocr_reader, _easyocr_init_failed
    if _easyocr_init_failed:
        return None
        
    if _easyocr_reader is None:
        with _easyocr_lock:
            if _easyocr_reader is None and not _easyocr_init_failed:
                try:
                    import easyocr
                    logger.info("Initializing local EasyOCR reader (English, CPU mode)...")
                    # gpu=False ensures portability across CPU-only Windows systems
                    _easyocr_reader = easyocr.Reader(['en'], gpu=False, verbose=False)
                    logger.info("EasyOCR reader initialized successfully.")
                except Exception as e:
                    logger.warning(f"EasyOCR initialization failed: {e}")
                    _easyocr_init_failed = True
                    return None
            
    return _easyocr_reader


import cv2

def extract_text_easyocr(image: np.ndarray) -> Tuple[str, float, bool]:
    """
    Extract text from an image using EasyOCR with spatial reading-order sorting.
    Performance optimized with fast CPU scaling (max 1024px).
    Returns:
      (extracted_text, average_confidence [0.0 to 1.0], success_flag)
    """
    reader = get_easyocr_reader()
    if reader is None:
        return "", 0.0, False

    try:
        # Resize image for fast CPU inference if resolution is high (> 1024px)
        h, w = image.shape[:2]
        max_dim = max(h, w)
        if max_dim > 1024:
            scale = 1024.0 / max_dim
            proc_img = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            proc_img = image

        # EasyOCR readtext uses PyTorch engine, execute under thread lock
        with _easyocr_lock:
            results = reader.readtext(proc_img)
        if not results:
            return "", 0.0, True

        # Sort detections in natural reading order (top-to-bottom, left-to-right)
        # Bounding box is [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        parsed_boxes = []
        for bbox, text, prob in results:
            cleaned = text.strip()
            if cleaned:
                # Top-left y and x
                y_top = min(pt[1] for pt in bbox)
                x_left = min(pt[0] for pt in bbox)
                parsed_boxes.append({
                    'y': y_top,
                    'x': x_left,
                    'text': cleaned,
                    'prob': float(prob)
                })

        if not parsed_boxes:
            return "", 0.0, True

        # Sort primarily by y (with 18px line grouping tolerance) then by x
        parsed_boxes.sort(key=lambda b: (round(b['y'] / 18.0) * 18.0, b['x']))

        words = [b['text'] for b in parsed_boxes]
        confidences = [b['prob'] for b in parsed_boxes]

        extracted_text = " ".join(words)
        avg_confidence = (sum(confidences) / len(confidences)) if confidences else 0.0
        
        return extracted_text, avg_confidence, True
    except Exception as e:
        logger.warning(f"EasyOCR extraction failed: {e}")
        return "", 0.0, False
