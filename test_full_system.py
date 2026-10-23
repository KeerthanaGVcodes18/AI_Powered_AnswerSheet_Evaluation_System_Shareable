"""
Comprehensive Full System Test Suite & Accuracy Verification
for AI Powered Automated AnswerSheet Evaluation System
"""

import os
import sys
import unittest
import json
import numpy as np
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from config import Config, ensure_directories
from database import (
    init_db, get_db_connection, create_user, get_user_by_email,
    add_question_paper, get_question_paper_by_subject,
    add_model_paper, get_model_paper_by_subject,
    add_student_script, get_student_scripts,
    save_evaluation, save_result, get_result_by_usn_and_subject,
    clear_all_evaluation_data
)
from evaluator.nlp_processor import (
    tokenize_words, extract_keywords, extract_concepts,
    calculate_keyword_coverage, calculate_concept_coverage,
    calculate_tfidf_similarity, calculate_relevance, calculate_completeness
)
from evaluator.sbert_similarity import get_sbert_model, get_embeddings, calculate_semantic_similarity
from evaluator.feature_extractor import FEATURE_NAMES, extract_all_features, get_feature_vector
from evaluator.random_forest_model import get_random_forest_model, predict_score, fallback_deterministic_score
from evaluator.grading import calculate_grade, get_grade_details
from evaluator.feedback import generate_local_feedback, analyze_student_answer_sheet
from evaluator.ocr.image_preprocessor import preprocess_image_for_ocr
from train_model import train_and_save_model, load_training_samples, build_training_matrix
from app import create_app

class TestSystemFull(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        print("\n=======================================================")
        print("  INITIATING FULL SYSTEM TEST & ACCURACY EVALUATION  ")
        print("=======================================================\n")
        ensure_directories()
        init_db()

    def test_01_config_directories(self):
        """Verify essential project directory structure."""
        self.assertTrue(Config.UPLOAD_FOLDER.exists())
        self.assertTrue(Config.QUESTION_PAPERS_DIR.exists())
        self.assertTrue(Config.MODEL_PAPERS_DIR.exists())
        self.assertTrue(Config.STUDENT_SCRIPTS_DIR.exists())
        self.assertTrue(Config.MODELS_DIR.exists())
        self.assertTrue(Config.RANDOM_FOREST_DIR.exists())

    def test_02_database_crud(self):
        """Test SQLite database initialization, user creation, paper insertion, and queries."""
        test_email = f"test_teacher_{os.urandom(4).hex()}@university.edu"
        user_id = create_user("Dr. Test Professor", test_email, "hashed_pwd_123", "teacher")
        self.assertIsNotNone(user_id)

        user = get_user_by_email(test_email)
        self.assertIsNotNone(user)
        self.assertEqual(user['name'], "Dr. Test Professor")

        # Question & Model Paper insertion
        qp_id = add_question_paper(user_id, "Test Subject", "qp.pdf", Config.QUESTION_PAPERS_DIR / "qp.pdf")
        mp_id = add_model_paper(user_id, "Test Subject", "mp.pdf", Config.MODEL_PAPERS_DIR / "mp.pdf")
        self.assertIsNotNone(qp_id)
        self.assertIsNotNone(mp_id)

        qp = get_question_paper_by_subject("Test Subject")
        mp = get_model_paper_by_subject("Test Subject")
        self.assertIsNotNone(qp)
        self.assertIsNotNone(mp)
        self.assertEqual(qp['subject'], "Test Subject")

        # Student script insertion
        script_id = add_student_script("Test Student", "1BC21CS099", "Test Subject", "script.pdf", Config.STUDENT_SCRIPTS_DIR / "script.pdf")
        self.assertIsNotNone(script_id)

        save_evaluation(script_id, extracted_text="Sample student answer", similarity_score=0.85, predicted_score=8.5, grade="A", feedback="Good work")
        save_result(script_id, "Test Student", "1BC21CS099", "Test Subject", score=8.5, maximum_marks=10.0, grade="A", feedback="Good work")

        res = get_result_by_usn_and_subject("1BC21CS099", "Test Subject")
        self.assertIsNotNone(res)
        self.assertEqual(res['score'], 8.5)
        self.assertEqual(res['grade'], "A")

    def test_03_nlp_processor(self):
        """Test NLP word tokenization, keyword extraction, TF-IDF cosine similarity, concept overlap."""
        text = "Virtual memory allows execution of processes that may not be completely in physical memory. Paging divides virtual memory."
        tokens = tokenize_words(text, remove_stopwords=True)
        self.assertIn("virtual", tokens)
        self.assertIn("memory", tokens)

        kw = extract_keywords(text, top_n=5)
        self.assertTrue(len(kw) > 0)

        concepts = extract_concepts(text)
        self.assertIn("virtual memory", concepts)

        model_ans = "Virtual memory divides memory into pages and frames for process execution."
        kw_cov, matched, missing = calculate_keyword_coverage(text, model_ans)
        self.assertGreater(kw_cov, 0.0)

        tfidf_sim = calculate_tfidf_similarity(text, model_ans)
        self.assertGreater(tfidf_sim, 0.0)
        self.assertLessEqual(tfidf_sim, 1.0)

    def test_04_sbert_embeddings(self):
        """Test Sentence-BERT dense vector embeddings and cosine similarity."""
        text1 = "Paging is a memory management scheme that eliminates physical memory fragmentation."
        text2 = "Paging divides virtual memory into pages and maps them to physical frames."
        
        emb1 = get_embeddings(text1)
        self.assertIsNotNone(emb1)
        self.assertEqual(emb1.shape[1], 384)

        sim = calculate_semantic_similarity(text1, text2)
        self.assertGreaterEqual(sim, 0.0)
        self.assertLessEqual(sim, 1.0)
        self.assertGreater(sim, 0.5)  # Highly semantically similar

    def test_05_feature_extraction(self):
        """Test 8-dimensional feature vector extraction."""
        student_text = "TCP three way handshake uses SYN, SYN-ACK and ACK packets to establish connections."
        model_text = "The TCP three-way handshake establishes connection using SYN, SYN-ACK, and ACK packets."
        question_text = "Explain TCP three-way handshake."

        feats = extract_all_features(student_text, question_text, model_text, ocr_quality=0.95)
        self.assertIn('sbert_similarity', feats)
        self.assertIn('tfidf_similarity', feats)
        self.assertIn('keyword_coverage', feats)

        vec = get_feature_vector(feats)
        self.assertEqual(vec.shape, (1, len(FEATURE_NAMES)))

    def test_06_grading_and_feedback(self):
        """Test letter grade assignment and local student feedback synthesis."""
        self.assertEqual(calculate_grade(9.5, 10.0), 'A+')
        self.assertEqual(calculate_grade(8.2, 10.0), 'A')
        self.assertEqual(calculate_grade(7.1, 10.0), 'B+')
        self.assertEqual(calculate_grade(6.2, 10.0), 'B')
        self.assertEqual(calculate_grade(5.2, 10.0), 'C')
        self.assertEqual(calculate_grade(4.1, 10.0), 'D')
        self.assertEqual(calculate_grade(2.0, 10.0), 'F')

        details = get_grade_details(8.5, 10.0)
        self.assertEqual(details['grade'], 'A')
        self.assertEqual(details['descriptor'], 'Excellent')

        feats = {'ocr_quality': 0.95, 'word_count': 150, 'sbert_similarity': 0.88}
        fb = generate_local_feedback(8.5, 10.0, 'A', feats, student_text="Virtual memory and paging explanation", student_name="Alice")
        self.assertIsInstance(fb, str)
        self.assertTrue(len(fb) > 10)

    def test_07_opencv_image_processing(self):
        """Test OpenCV preprocessing pipeline on synthetic image."""
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        img.fill(240)  # White image
        processed = preprocess_image_for_ocr(img, for_handwriting=True)
        self.assertEqual(processed.shape, (100, 200))

    def test_08_flask_web_routes(self):
        """Test Flask application endpoints using Flask test client."""
        app = create_app()
        app.config['TESTING'] = True
        client = app.test_client()

        # GET Home Page
        res = client.get('/')
        self.assertEqual(res.status_code, 200)

        # GET About Page
        res = client.get('/about')
        self.assertEqual(res.status_code, 200)

        # GET Support Page
        res = client.get('/support')
        self.assertEqual(res.status_code, 200)

        # GET Settings Page
        res = client.get('/settings')
        self.assertEqual(res.status_code, 200)

        # GET Student Lookup Page
        res = client.get('/student/lookup')
        self.assertEqual(res.status_code, 200)

        # GET Teacher Login Page
        res = client.get('/auth/login')
        self.assertEqual(res.status_code, 200)

        # GET Teacher Register Page
        res = client.get('/auth/register')
        self.assertEqual(res.status_code, 200)

    def test_09_model_training_and_accuracy(self):
        """
        Train Random Forest model on calibration dataset, measure regression metrics,
        and calculate accuracy percentage.
        """
        rf, model_path = train_and_save_model()
        self.assertTrue(model_path.exists())

        dataset_path = Config.TRAINING_DATA_DIR / 'demonstration_dataset.json'
        samples = load_training_samples(dataset_path)
        X, y_true = build_training_matrix(samples)

        y_pred = rf.predict(X)

        mae = np.mean(np.abs(y_true - y_pred))
        mse = np.mean((y_true - y_pred) ** 2)
        rmse = np.sqrt(mse)
        
        # Mean percentage error relative to 10-point scale
        max_score = 10.0
        score_accuracy_pct = (1.0 - (mae / max_score)) * 100.0

        # Grade match percentage
        grade_matches = 0
        for true_score, pred_score in zip(y_true, y_pred):
            true_g = calculate_grade(true_score, max_score)
            pred_g = calculate_grade(pred_score, max_score)
            if true_g == pred_g:
                grade_matches += 1
        grade_accuracy_pct = (grade_matches / len(y_true)) * 100.0

        print("\n-------------------------------------------------------")
        print("         MODEL CALIBRATION ACCURACY REPORT             ")
        print("-------------------------------------------------------")
        print(f" Total Training Samples  : {len(samples)}")
        print(f" Mean Absolute Error (MAE): {mae:.3f} marks")
        print(f" Mean Squared Error (MSE) : {mse:.3f}")
        print(f" Root Mean Sq. Error (RMSE): {rmse:.3f}")
        print(f" Score Accuracy Percentage: {score_accuracy_pct:.2f}%")
        print(f" Grade Match Accuracy     : {grade_accuracy_pct:.2f}%")
        print("-------------------------------------------------------\n")

        self.assertLess(mae, 1.0)
        self.assertGreaterEqual(score_accuracy_pct, 90.0)
        self.assertGreaterEqual(grade_accuracy_pct, 70.0)

if __name__ == '__main__':
    unittest.main()
