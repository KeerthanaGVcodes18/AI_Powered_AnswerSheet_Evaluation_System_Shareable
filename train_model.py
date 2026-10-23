"""
Model Training Script for AI Powered Automated AnswerSheet Evaluation System

NOTICE:
This script contains a clearly marked DEMONSTRATION calibration dataset for the Random Forest
evaluator. It is provided to establish the feature vector pipeline and verify model persistence.
It does NOT represent real-world teacher grading accuracy.
Educators should replace 'data/training/demonstration_dataset.json' with actual verified student
answer sheets and human teacher awarded marks.
"""

import json
import logging
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

from config import Config, ensure_directories
from evaluator.feature_extractor import FEATURE_NAMES, extract_all_features, get_feature_vector

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# Clearly marked demonstration dataset format
DEMONSTRATION_SAMPLES = [
    {
        "description": "Exemplary answer with complete conceptual and keyword coverage",
        "question": "Explain the concept of Virtual Memory and Paging in Operating Systems.",
        "model_answer": "Virtual memory is a memory management technique that provides an idealized abstraction of the storage resources. It allows execution of processes that may not be completely in physical memory. Paging divides virtual memory into fixed-sized blocks called pages and physical memory into frames. The Page Table translates virtual addresses to physical addresses using page numbers and offsets.",
        "student_answer": "Virtual memory is a storage allocation scheme where secondary memory can be addressed as main memory. Paging breaks physical memory into fixed frames and virtual memory into pages. The page table maps page numbers to frame numbers, allowing non-contiguous allocation and process execution even if total memory is larger than RAM.",
        "ocr_quality": 1.0,
        "teacher_awarded_score": 9.5
    },
    {
        "description": "Strong answer with minor formatting variation",
        "question": "Explain the concept of Virtual Memory and Paging in Operating Systems.",
        "model_answer": "Virtual memory is a memory management technique that provides an idealized abstraction of the storage resources. It allows execution of processes that may not be completely in physical memory. Paging divides virtual memory into fixed-sized blocks called pages and physical memory into frames. The Page Table translates virtual addresses to physical addresses using page numbers and offsets.",
        "student_answer": "Virtual memory abstracts physical storage allowing execution of programs exceeding RAM size. Paging organizes memory into pages and physical frames using a page table for translation.",
        "ocr_quality": 0.98,
        "teacher_awarded_score": 8.8
    },
    {
        "description": "Good answer with slight omissions in translation mechanics",
        "question": "Explain the concept of Virtual Memory and Paging in Operating Systems.",
        "model_answer": "Virtual memory is a memory management technique that provides an idealized abstraction of the storage resources. It allows execution of processes that may not be completely in physical memory. Paging divides virtual memory into fixed-sized blocks called pages and physical memory into frames. The Page Table translates virtual addresses to physical addresses using page numbers and offsets.",
        "student_answer": "Virtual memory allows the computer to run programs larger than available RAM using disk space. Paging divides memory into fixed blocks named pages and physical frames. It prevents external fragmentation.",
        "ocr_quality": 0.95,
        "teacher_awarded_score": 7.5
    },
    {
        "description": "Solid B-grade answer covering basic paging",
        "question": "Explain the concept of Virtual Memory and Paging in Operating Systems.",
        "model_answer": "Virtual memory is a memory management technique that provides an idealized abstraction of the storage resources. It allows execution of processes that may not be completely in physical memory. Paging divides virtual memory into fixed-sized blocks called pages and physical memory into frames. The Page Table translates virtual addresses to physical addresses using page numbers and offsets.",
        "student_answer": "Virtual memory maps virtual addresses to physical RAM addresses. Paging splits memory into fixed size blocks.",
        "ocr_quality": 0.92,
        "teacher_awarded_score": 6.5
    },
    {
        "description": "Average answer with basic definitions but missing depth",
        "question": "Explain the concept of Virtual Memory and Paging in Operating Systems.",
        "model_answer": "Virtual memory is a memory management technique that provides an idealized abstraction of the storage resources. It allows execution of processes that may not be completely in physical memory. Paging divides virtual memory into fixed-sized blocks called pages and physical memory into frames. The Page Table translates virtual addresses to physical addresses using page numbers and offsets.",
        "student_answer": "Virtual memory is used when RAM is full. Memory is divided into pages and frames.",
        "ocr_quality": 0.90,
        "teacher_awarded_score": 5.0
    },
    {
        "description": "Passable answer with minimal key terminology",
        "question": "Explain the concept of Virtual Memory and Paging in Operating Systems.",
        "model_answer": "Virtual memory is a memory management technique that provides an idealized abstraction of the storage resources. It allows execution of processes that may not be completely in physical memory. Paging divides virtual memory into fixed-sized blocks called pages and physical memory into frames. The Page Table translates virtual addresses to physical addresses using page numbers and offsets.",
        "student_answer": "Virtual memory uses hard drive space as extra memory for running programs.",
        "ocr_quality": 0.88,
        "teacher_awarded_score": 4.0
    },
    {
        "description": "Poor answer with vague and irrelevant statements",
        "question": "Explain the concept of Virtual Memory and Paging in Operating Systems.",
        "model_answer": "Virtual memory is a memory management technique that provides an idealized abstraction of the storage resources. It allows execution of processes that may not be completely in physical memory. Paging divides virtual memory into fixed-sized blocks called pages and physical memory into frames. The Page Table translates virtual addresses to physical addresses using page numbers and offsets.",
        "student_answer": "Memory is stored inside the computer hard drive and CPU processes instructions.",
        "ocr_quality": 0.85,
        "teacher_awarded_score": 2.0
    },
    {
        "description": "Completely irrelevant answer",
        "question": "Explain the concept of Virtual Memory and Paging in Operating Systems.",
        "model_answer": "Virtual memory is a memory management technique that provides an idealized abstraction of the storage resources. It allows execution of processes that may not be completely in physical memory. Paging divides virtual memory into fixed-sized blocks called pages and physical memory into frames. The Page Table translates virtual addresses to physical addresses using page numbers and offsets.",
        "student_answer": "Photosynthesis is the biological process by which green plants convert light energy into chemical energy.",
        "ocr_quality": 1.0,
        "teacher_awarded_score": 0.0
    },
    {
        "description": "Scanned answer with good content but moderate OCR noise",
        "question": "Define TCP three-way handshake.",
        "model_answer": "The TCP three-way handshake establishes a reliable connection. 1. Client sends SYN packet to server. 2. Server responds with SYN-ACK packet. 3. Client replies with ACK packet.",
        "student_answer": "TCP connection establishment uses 3 way handshake. Client sends SYN, Server sends SYN ACK, and Client completes with ACK.",
        "ocr_quality": 0.80,
        "teacher_awarded_score": 8.5
    },
    {
        "description": "Average TCP answer with missing ACK step",
        "question": "Define TCP three-way handshake.",
        "model_answer": "The TCP three-way handshake establishes a reliable connection. 1. Client sends SYN packet to server. 2. Server responds with SYN-ACK packet. 3. Client replies with ACK packet.",
        "student_answer": "TCP handshake uses SYN and SYN-ACK packets between client and server.",
        "ocr_quality": 0.85,
        "teacher_awarded_score": 6.0
    },
    {
        "description": "Weak TCP answer with terminology confusion",
        "question": "Define TCP three-way handshake.",
        "model_answer": "The TCP three-way handshake establishes a reliable connection. 1. Client sends SYN packet to server. 2. Server responds with SYN-ACK packet. 3. Client replies with ACK packet.",
        "student_answer": "TCP is a transport layer protocol that sends packets across routers.",
        "ocr_quality": 0.90,
        "teacher_awarded_score": 2.5
    }
]


def save_demonstration_dataset(dataset_path: Path):
    """Save the demonstration training dataset to disk for user inspection/replacement."""
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dataset_path, 'w', encoding='utf-8') as f:
        json.dump(DEMONSTRATION_SAMPLES, f, indent=2)
    logger.info(f"Demonstration training dataset saved to {dataset_path}")


def load_training_samples(dataset_path: Path):
    """Load training samples from JSON file or default samples."""
    if dataset_path.exists():
        with open(dataset_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return DEMONSTRATION_SAMPLES


def build_training_matrix(samples):
    """
    Extract feature vectors from each sample to build X (features) and y (scores).
    """
    X_rows = []
    y_values = []

    logger.info(f"Extracting features for {len(samples)} training samples...")
    for idx, sample in enumerate(samples):
        features = extract_all_features(
            student_text=sample['student_answer'],
            question_text=sample.get('question', ''),
            model_text=sample.get('model_answer', ''),
            ocr_quality=sample.get('ocr_quality', 1.0)
        )
        
        vector = [features[feat] for feat in FEATURE_NAMES]
        X_rows.append(vector)
        y_values.append(float(sample['teacher_awarded_score']))

    return np.array(X_rows, dtype=np.float32), np.array(y_values, dtype=np.float32)


def train_and_save_model():
    """Train Random Forest regressor and persist model with joblib."""
    ensure_directories()
    
    dataset_file = Config.TRAINING_DATA_DIR / 'demonstration_dataset.json'
    save_demonstration_dataset(dataset_file)

    samples = load_training_samples(dataset_file)
    X, y = build_training_matrix(samples)

    logger.info(f"Training Random Forest Regressor on {len(X)} samples with {X.shape[1]} features...")
    
    # Configure Random Forest Regressor
    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        min_samples_split=2,
        random_state=42
    )
    
    rf.fit(X, y)

    # Compute training metrics
    y_pred = rf.predict(X)
    mae = mean_absolute_error(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    logger.info(f"Model Training Summary (Calibration Dataset):")
    logger.info(f"  - Mean Absolute Error (MAE): {mae:.3f} marks")
    logger.info(f"  - Mean Squared Error (MSE):  {mse:.3f}")
    logger.info(f"  - R2 Score:                  {r2:.3f}")
    logger.info("  * Note: Demonstration accuracy is for pipeline calibration, not a guarantee of real-world evaluation accuracy.")

    # Save model
    model_save_path = Config.RANDOM_FOREST_DIR / 'rf_evaluator.joblib'
    joblib.dump(rf, str(model_save_path))
    logger.info(f"Trained Random Forest model successfully saved to: {model_save_path}")

    # Feature Importance analysis
    importances = rf.feature_importances_
    logger.info("Feature Importances:")
    for feat_name, imp in zip(FEATURE_NAMES, importances):
        logger.info(f"  - {feat_name:<25}: {imp:.4f}")

    return rf, model_save_path


if __name__ == '__main__':
    train_and_save_model()
