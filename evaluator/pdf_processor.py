import re
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import fitz  # PyMuPDF
import pypdf
import numpy as np

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """
    Clean and normalize extracted text while preserving academic terms and structure.
    - Resolves hyphenated words broken across line breaks.
    - Normalizes multiple spaces, tabs, and newlines.
    - Strips non-printable ASCII noise while keeping standard punctuation.
    """
    if not text:
        return ""
    
    # Merge hyphenated linebreaks (e.g., "distri-\nbuted" -> "distributed")
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    
    # Replace carriage returns and excessive whitespace
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()


def extract_digital_text_pymupdf(pdf_path: Path) -> Tuple[str, int]:
    """Extract text from all pages of a PDF using PyMuPDF."""
    text_content = []
    page_count = 0
    try:
        doc = fitz.open(pdf_path)
        page_count = len(doc)
        for page_num in range(page_count):
            page = doc[page_num]
            page_text = page.get_text("text")
            if page_text:
                text_content.append(page_text.strip())
        doc.close()
    except Exception as e:
        logger.warning(f"PyMuPDF text extraction failed for {pdf_path}: {e}")
        
    return clean_text("\n\n".join(text_content)), page_count


def extract_digital_text_pypdf(pdf_path: Path) -> Tuple[str, int]:
    """Fallback text extraction using pypdf."""
    text_content = []
    page_count = 0
    try:
        reader = pypdf.PdfReader(str(pdf_path))
        page_count = len(reader.pages)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_content.append(page_text.strip())
    except Exception as e:
        logger.warning(f"pypdf text extraction failed for {pdf_path}: {e}")
        
    return clean_text("\n\n".join(text_content)), page_count


def is_digital_pdf(extracted_text: str, page_count: int, min_chars_per_page: int = 40) -> bool:
    """
    Determine whether a PDF is digital/typed or scanned based on extracted character density.
    If meaningful text (e.g. >= 40 characters per page average) is extracted, it is considered digital.
    """
    if not extracted_text or page_count == 0:
        return False
    
    # Filter only alphanumeric characters
    alnum_chars = [c for c in extracted_text if c.isalnum()]
    if len(alnum_chars) < (min_chars_per_page * page_count):
        return False
        
    return True


def render_pdf_to_images(pdf_path: Path, dpi: int = 300) -> List[np.ndarray]:
    """
    Render PDF pages into high-resolution OpenCV-compatible BGR images (numpy arrays).
    Used for scanned/handwritten answer sheets requiring image preprocessing and OCR.
    """
    images = []
    try:
        doc = fitz.open(pdf_path)
        # 72 points per inch default in PDF, matrix zoom factor = dpi / 72
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            pix = page.get_pixmap(matrix=mat, alpha=False)
            
            # Convert PyMuPDF pixmap to numpy array (RGB -> BGR for OpenCV)
            img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 3:
                # Convert RGB to BGR for OpenCV standard
                img_bgr = img_array[..., ::-1].copy()
                images.append(img_bgr)
            elif pix.n == 1:
                # Grayscale to BGR
                img_bgr = np.stack((img_array.squeeze(),)*3, axis=-1)
                images.append(img_bgr)
                
        doc.close()
    except Exception as e:
        logger.error(f"Error rendering PDF pages to images for {pdf_path}: {e}")
        raise
        
    return images


def process_pdf(pdf_path: Path) -> Dict[str, Any]:
    """
    Main PDF processing entry point:
    1. Attempts direct text extraction using PyMuPDF and pypdf.
    2. Determines if the document is a Digital PDF or a Scanned/Handwritten PDF.
    3. If Digital: returns clean text immediately (OCR is skipped for performance).
    4. If Scanned: renders page images at 300 DPI for subsequent OpenCV and OCR processing.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    # 1. Try PyMuPDF extraction first
    extracted_text, page_count = extract_digital_text_pymupdf(pdf_path)
    
    # Fallback to pypdf if PyMuPDF returned no text
    if not extracted_text:
        extracted_text, count_pypdf = extract_digital_text_pypdf(pdf_path)
        if page_count == 0:
            page_count = count_pypdf

    # 2. PDF Type Detection
    is_digital = is_digital_pdf(extracted_text, page_count)

    result = {
        'pdf_path': str(pdf_path),
        'filename': pdf_path.name,
        'page_count': page_count,
        'is_digital': is_digital,
        'pdf_type': 'digital' if is_digital else 'scanned',
        'text': extracted_text if is_digital else '',
        'images': []
    }

    # 3. If scanned, render images for vision/OCR pipeline
    if not is_digital:
        logger.info(f"PDF '{pdf_path.name}' detected as Scanned/Handwritten. Rendering pages to images for OCR...")
        result['images'] = render_pdf_to_images(pdf_path, dpi=300)
    else:
        logger.info(f"PDF '{pdf_path.name}' detected as Digital/Typed. Direct text extraction successful ({len(extracted_text)} chars). OCR skipped.")

    return result
