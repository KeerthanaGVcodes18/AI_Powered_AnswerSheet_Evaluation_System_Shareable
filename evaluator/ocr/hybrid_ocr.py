import logging
from typing import List, Dict, Any, Tuple
import numpy as np

from evaluator.ocr.image_preprocessor import preprocess_image_for_ocr
from evaluator.ocr.tesseract_ocr import extract_text_tesseract, is_tesseract_available
from evaluator.ocr.easyocr_ocr import extract_text_easyocr
from evaluator.pdf_processor import clean_text

logger = logging.getLogger(__name__)


def extract_text_from_image_hybrid(image: np.ndarray) -> Dict[str, Any]:
    """
    Process a single page image with Hybrid OCR (OpenCV + Tesseract + EasyOCR):
    1. Preprocesses image using OpenCV (contrast, deskew, noise reduction, thresholding).
    2. Runs Tesseract OCR and EasyOCR.
    3. Selects / merges the higher-quality result based on confidence and character density.
    """
    # 1. OpenCV Preprocessing
    try:
        preprocessed_img = preprocess_image_for_ocr(image, for_handwriting=True)
    except Exception as e:
        logger.warning(f"Image preprocessing warning: {e}. Using raw image.")
        preprocessed_img = image

    # 2. Fast-Path Optimization: If Tesseract succeeds with text, use it immediately
    if is_tesseract_available():
        tess_text, tess_conf, tess_ok = extract_text_tesseract(preprocessed_img)
        tess_word_count = len(tess_text.split())
        
        # Fast-path optimization: use Tesseract when valid text is extracted
        if tess_ok and tess_word_count >= 5:
            return {
                'text': clean_text(tess_text),
                'confidence': round(max(tess_conf, 0.65), 3),
                'engine': 'Tesseract (Fast-Path)',
                'success': True
            }
    else:
        tess_text, tess_conf, tess_ok = "", 0.0, False

    # 3. Comprehensive Pass: Run EasyOCR if Tesseract was unavailable or low confidence
    easy_text, easy_conf, easy_ok = extract_text_easyocr(preprocessed_img)
    easy_word_count = len(easy_text.split())

    # 4. Decision Logic
    if easy_ok and easy_text and (not tess_ok or easy_word_count >= tess_word_count or easy_conf > tess_conf):
        chosen_text = easy_text
        chosen_conf = easy_conf
        engine_used = "EasyOCR"
    elif tess_ok and tess_text:
        chosen_text = tess_text
        chosen_conf = tess_conf
        engine_used = "Tesseract"
    else:
        chosen_text = ""
        chosen_conf = 0.0
        engine_used = "None"

    return {
        'text': clean_text(chosen_text),
        'confidence': round(chosen_conf, 3),
        'engine': engine_used,
        'success': bool(chosen_text.strip())
    }


def process_scanned_images_hybrid(images: List[np.ndarray]) -> Dict[str, Any]:
    """
    Process a list of page images from a scanned/handwritten PDF document.
    Returns:
      {
        'text': str,
        'ocr_quality': float,
        'ocr_used': str,
        'page_count': int,
        'success': bool,
        'error_message': Optional[str]
      }
    """
    if not images:
        return {
            'text': '',
            'ocr_quality': 0.0,
            'ocr_used': 'None',
            'page_count': 0,
            'success': False,
            'error_message': 'No page images available for OCR processing.'
        }

    all_page_texts = []
    confidences = []
    engines_used = set()

    for idx, img in enumerate(images):
        logger.info(f"Running Hybrid OCR on page {idx + 1}/{len(images)}...")
        page_res = extract_text_from_image_hybrid(img)
        
        if page_res['text']:
            all_page_texts.append(page_res['text'])
            confidences.append(page_res['confidence'])
            engines_used.add(page_res['engine'])

    final_text = "\n\n".join(all_page_texts)
    avg_quality = (sum(confidences) / len(confidences)) if confidences else 0.0
    combined_engines = " + ".join(sorted(list(engines_used))) if engines_used else "None"

    success = bool(final_text.strip())
    error_msg = None if success else "Failed to extract legible text from scanned document via OCR engines."

    return {
        'text': final_text,
        'ocr_quality': round(avg_quality, 3),
        'ocr_used': combined_engines,
        'page_count': len(images),
        'success': success,
        'error_message': error_msg
    }
