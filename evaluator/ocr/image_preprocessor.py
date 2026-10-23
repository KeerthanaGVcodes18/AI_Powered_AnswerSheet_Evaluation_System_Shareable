import cv2
import numpy as np
import logging
from typing import Tuple

logger = logging.getLogger(__name__)


def deskew_image(image: np.ndarray) -> np.ndarray:
    """
    Deskew an image if slight page rotation is detected.
    Uses contour bounding box angle calculation.
    """
    try:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Invert colors so text is white
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        
        # Find all foreground pixels
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 100:
            return image

        angle = cv2.minAreaRect(coords)[-1]
        
        # Adjust angle
        if angle < -45:
            angle = -(90 + angle)
        elif angle > 45:
            angle = 90 - angle
        else:
            angle = -angle

        # If angle is very small, skip rotating
        if abs(angle) < 0.5 or abs(angle) > 20:
            return image

        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated
    except Exception as e:
        logger.debug(f"Deskewing skipped: {e}")
        return image


def enhance_contrast(gray_img: np.ndarray) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to normalize illumination."""
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(gray_img)


def preprocess_image_for_ocr(image: np.ndarray, for_handwriting: bool = True) -> np.ndarray:
    """
    OpenCV preprocessing pipeline optimized for scanned/handwritten answer sheets:
    1. Grayscale conversion
    2. Deskewing (if tilt detected)
    3. Stroke-preserving bilateral filtering (retains fine pen strokes while removing paper grain)
    4. CLAHE illumination balancing
    5. Adaptive binarization with morphological cleanup
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    # 1. Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 2. Deskew page if rotated
    gray = deskew_image(gray)

    # 3. Stroke-preserving bilateral filter (d=5 avoids blurring fine ink strokes)
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)

    # 4. Enhance contrast across page
    enhanced = enhance_contrast(denoised)

    # 5. Adaptive Thresholding with morphological stroke recovery
    if for_handwriting:
        # Gaussian adaptive thresholding handles uneven shadow/pen gradients better than global Otsu
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
        )
        # Gentle morphological closing (2x2) to seal faint micro-breaks in cursive loops
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return binary
    else:
        # Standard threshold for printed/typed text
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 8
        )
        return binary
