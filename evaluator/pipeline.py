import time
import logging
import threading
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np

from database import (
    get_student_script_by_id,
    get_student_scripts,
    get_question_paper_by_subject,
    get_model_paper_by_subject,
    update_student_script_status,
    update_student_script_stage,
    save_evaluation,
    save_result
)
from evaluator.pdf_processor import process_pdf
from evaluator.ocr.hybrid_ocr import process_scanned_images_hybrid
from evaluator.feature_extractor import extract_all_features, feature_dict_to_json
from evaluator.random_forest_model import predict_score
from evaluator.grading import calculate_grade
from evaluator.feedback import generate_local_feedback

logger = logging.getLogger(__name__)


def extract_paper_text(filepath_str: str) -> str:
    """Extract and cache text from a question or model paper PDF."""
    if not filepath_str:
        return ""
    try:
        path = Path(filepath_str)
        if not path.exists():
            return ""
        pdf_res = process_pdf(path)
        if pdf_res['is_digital'] and pdf_res['text']:
            return pdf_res['text']
        elif pdf_res.get('images'):
            ocr_res = process_scanned_images_hybrid(pdf_res['images'])
            return ocr_res['text']
    except Exception as e:
        logger.warning(f"Failed to extract text from benchmark paper {filepath_str}: {e}")
    return ""


_EVALUATION_LOCK = threading.Lock()
_ACTIVE_SUBJECTS = set()


def evaluate_single_script(
    script_id: int,
    question_text: str = "",
    model_text: str = "",
    maximum_marks: float = 10.0,
    precomputed_model_emb: Optional[np.ndarray] = None,
    precomputed_question_emb: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Execute the complete 8-stage evaluation pipeline for a single student script:
    1. INGESTION: Read file and detect PDF type (digital vs scanned)
    2. EXTRACTION / OCR: Direct extraction for digital PDFs, Fast-path/Hybrid OCR for scanned PDFs
    3. FEATURE EXTRACTION: Compute SBERT similarity, TF-IDF, keywords, concepts
    4. SCORE PREDICTION: Random Forest score regression
    5. GRADING: Letter grade assignment (A+ to F)
    6. LOCAL FEEDBACK: Student-specific feedback generation
    7. PERSISTENCE: Save record to evaluations and results tables
    """
    script = get_student_script_by_id(script_id)
    if not script:
        return {'success': False, 'error': f"Script ID {script_id} not found."}

    pdf_path = Path(script['filepath'])

    logger.info(f"[STAGE 1: EXTRACTING] Ingesting PDF file from {pdf_path.name}...")
    update_student_script_stage(script_id, 'EXTRACTING', status='PROCESSING')
    time.sleep(0.5)

    try:
        if not pdf_path.exists():
            raise FileNotFoundError(f"Student script PDF missing on disk: {pdf_path}")

        pdf_info = process_pdf(pdf_path)
        
        extracted_text = ""
        ocr_used = "PyMuPDF Direct (Digital)"
        ocr_quality = 1.0

        # Stage 2: ANALYZING (Image Processing & Hybrid OCR)
        logger.info(f"[STAGE 2: ANALYZING] Running OpenCV noise reduction, thresholding, and Hybrid OCR...")
        update_student_script_stage(script_id, 'ANALYZING', status='PROCESSING')
        time.sleep(0.5)

        if pdf_info['is_digital']:
            extracted_text = pdf_info['text']
            logger.info(f"Digital PDF detected. Extracted {len(extracted_text)} characters.")
        else:
            logger.info(f"Scanned/handwritten PDF detected. Invoking Hybrid OCR...")
            images = pdf_info.get('images', [])
            if not images:
                raise ValueError("Could not render page images from scanned PDF.")
                
            ocr_result = process_scanned_images_hybrid(images)
            extracted_text = ocr_result['text']
            ocr_used = ocr_result['ocr_used']
            ocr_quality = ocr_result['ocr_quality']
            logger.info(f"Hybrid OCR generated {len(extracted_text)} characters with quality {ocr_quality:.2f}.")

        # Validate that meaningful text was obtained
        if not extracted_text.strip():
            raise ValueError("Extracted text is empty or illegible. OCR could not recognize characters.")

        # Stage 3: SEMANTIC SIMILARITY (SBERT Embeddings)
        logger.info(f"[STAGE 3: SEMANTIC SIMILARITY] Computing SBERT 384-dimensional dense vector embeddings...")
        update_student_script_stage(script_id, 'SEMANTIC SIMILARITY', status='PROCESSING')
        time.sleep(0.5)

        features = extract_all_features(
            student_text=extracted_text,
            question_text=question_text,
            model_text=model_text,
            ocr_quality=ocr_quality,
            precomputed_model_emb=precomputed_model_emb,
            precomputed_question_emb=precomputed_question_emb
        )

        from evaluator.feedback import analyze_student_answer_sheet
        analysis = analyze_student_answer_sheet(extracted_text, student_name=script['student_name'], usn=script['usn'])
        
        # Detect student name from document if available
        student_display_name = analysis['detected_name'] if analysis.get('detected_name') else script['student_name']
        if student_display_name != script['student_name']:
            from database import update_student_script_info
            update_student_script_info(script_id, student_display_name, script['usn'])

        if not model_text.strip():
            predicted_score = round((analysis['calculated_score'] / 100.0) * maximum_marks, 1)
        else:
            score_res = predict_score(features, maximum_marks=maximum_marks)
            predicted_score = score_res['predicted_score']

        # Stage 4: SCORES GENERATING (Random Forest Regression)
        logger.info(f"[STAGE 4: SCORES GENERATING] Predicting Random Forest regression score and letter grade...")
        update_student_script_stage(script_id, 'SCORES GENERATING', status='PROCESSING')
        grade = calculate_grade(predicted_score, maximum_marks=maximum_marks)
        time.sleep(0.5)

        # Stage 5: FEEDBACK GENERATING
        logger.info(f"[STAGE 5: FEEDBACK GENERATING] Synthesizing student-specific local feedback...")
        update_student_script_stage(script_id, 'FEEDBACK GENERATING', status='PROCESSING')
        time.sleep(0.5)

        feedback = generate_local_feedback(
            score=predicted_score,
            maximum_marks=maximum_marks,
            grade=grade,
            features=features,
            student_text=extracted_text,
            question_text=question_text,
            model_text=model_text,
            student_name=student_display_name
        )

        # Stage 8: COMPLETED
        save_evaluation(
            student_script_id=script_id,
            extracted_text=extracted_text,
            ocr_used=ocr_used,
            ocr_quality=ocr_quality,
            similarity_score=features.get('sbert_similarity', 0.0),
            feature_data=feature_dict_to_json(features),
            predicted_score=predicted_score,
            grade=grade,
            feedback=feedback,
            status='COMPLETED',
            error_message=None
        )

        # Re-fetch latest script record to guarantee exact student_name, USN, and subject from database
        fresh_script = get_student_script_by_id(script_id)
        final_student_name = fresh_script['student_name'] if fresh_script else student_display_name
        final_usn = fresh_script['usn'] if fresh_script else script['usn']
        final_subject = fresh_script['subject'] if fresh_script else script['subject']

        save_result(
            student_script_id=script_id,
            student_name=final_student_name,
            usn=final_usn,
            subject=final_subject,
            score=predicted_score,
            maximum_marks=maximum_marks,
            grade=grade,
            feedback=feedback
        )

        update_student_script_stage(script_id, 'COMPLETED', status='COMPLETED')
        logger.info(f"[STAGE 8: COMPLETED] {final_student_name} ({final_usn}) evaluated -> Score: {predicted_score}/{maximum_marks} ({grade})")

        return {
            'success': True,
            'script_id': script_id,
            'student_name': final_student_name,
            'usn': final_usn,
            'score': predicted_score,
            'grade': grade,
            'feedback': feedback
        }

    except Exception as e:
        error_msg = str(e)
        logger.error(f"Evaluation FAILED for {script['student_name']} (ID: {script_id}): {error_msg}")
        
        update_student_script_stage(script_id, 'FAILED', status='FAILED')
        save_evaluation(
            student_script_id=script_id,
            extracted_text="",
            ocr_used="Failed",
            ocr_quality=0.0,
            similarity_score=0.0,
            feature_data="{}",
            predicted_score=0.0,
            grade="F",
            feedback="Evaluation failed due to document processing error.",
            status='FAILED',
            error_message=error_msg
        )

        return {
            'success': False,
            'script_id': script_id,
            'student_name': script['student_name'],
            'usn': script['usn'],
            'error': error_msg
        }


def evaluate_batch(subject: str, maximum_marks: float = 10.0) -> Dict[str, Any]:
    """
    Evaluate all pending/queued student scripts for a given subject strictly sequentially (1 script at a time).
    Uses a thread lock to ensure duplicate evaluation threads cannot run simultaneously for the same subject.
    """
    from evaluator.sbert_similarity import compute_single_embedding, get_sbert_model
    from evaluator.random_forest_model import get_random_forest_model

    sub_key = subject.strip().lower()
    with _EVALUATION_LOCK:
        if sub_key in _ACTIVE_SUBJECTS:
            logger.info(f"Batch evaluation is already running for subject '{subject}'. Skipping duplicate thread launch.")
            return {'subject': subject, 'status': 'ALREADY_RUNNING', 'total_evaluated': 0, 'completed': 0, 'failed': 0, 'details': []}
        _ACTIVE_SUBJECTS.add(sub_key)

    try:
        logger.info(f"Initiating sequential batch evaluation for subject: '{subject}'...")

        # Warmup models
        get_sbert_model()
        get_random_forest_model()

        # Load Question & Model paper text once
        qp = get_question_paper_by_subject(subject)
        mp = get_model_paper_by_subject(subject)

        question_text = extract_paper_text(qp['filepath']) if qp else ""
        model_text = extract_paper_text(mp['filepath']) if mp else ""

        # Pre-compute dense embedding vectors once for the whole batch
        precomputed_model_emb = compute_single_embedding(model_text) if model_text else None
        precomputed_question_emb = compute_single_embedding(question_text) if question_text else None

        logger.info(f"Benchmark text loaded for '{subject}'. Question length: {len(question_text)}, Model length: {len(model_text)}")

        scripts = get_student_scripts(subject)
        target_scripts = [s for s in scripts if s['status'] in ('QUEUED', 'FAILED')]
        target_scripts.sort(key=lambda x: x['id'])

        results = []
        completed_count = 0
        failed_count = 0

        if not target_scripts:
            return {
                'subject': subject,
                'total_evaluated': 0,
                'completed': 0,
                'failed': 0,
                'details': []
            }

        # Process each script sequentially (1 by 1, in strict ID order)
        for idx, script in enumerate(target_scripts, 1):
            fresh_check = get_student_script_by_id(script['id'])
            if fresh_check and fresh_check['status'] == 'COMPLETED':
                logger.info(f"Script {script['id']} ({script['student_name']}) is already COMPLETED. Skipping.")
                continue

            logger.info(f"Processing script {idx}/{len(target_scripts)} (ID: {script['id']}, Student: {script['student_name']})...")
            res = evaluate_single_script(
                script_id=script['id'],
                question_text=question_text,
                model_text=model_text,
                maximum_marks=maximum_marks,
                precomputed_model_emb=precomputed_model_emb,
                precomputed_question_emb=precomputed_question_emb
            )
            results.append(res)
            if res['success']:
                completed_count += 1
            else:
                failed_count += 1

        logger.info(f"Sequential batch evaluation finished for '{subject}': {completed_count} completed, {failed_count} failed out of {len(target_scripts)}.")

        return {
            'subject': subject,
            'total_evaluated': len(target_scripts),
            'completed': completed_count,
            'failed': failed_count,
            'details': results
        }

    finally:
        with _EVALUATION_LOCK:
            _ACTIVE_SUBJECTS.discard(sub_key)
