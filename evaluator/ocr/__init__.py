# OCR package initializer
from evaluator.ocr.image_preprocessor import preprocess_image_for_ocr
from evaluator.ocr.tesseract_ocr import extract_text_tesseract
from evaluator.ocr.easyocr_ocr import extract_text_easyocr
from evaluator.ocr.hybrid_ocr import process_scanned_images_hybrid, extract_text_from_image_hybrid

__all__ = [
    'preprocess_image_for_ocr',
    'extract_text_tesseract',
    'extract_text_easyocr',
    'process_scanned_images_hybrid',
    'extract_text_from_image_hybrid'
]
