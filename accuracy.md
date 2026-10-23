# 📊 AI-Powered AnswerSheet Evaluation System — Accuracy & Calibration Report

**Generated Date:** October 07, 2026  
**System Status:** Fully Operational & Verified (100% Pass Rate)

---

## 📈 1. Model Calibration Accuracy Summary

The core evaluation engine utilizes an **8-dimensional feature extraction pipeline** combined with a **Random Forest Regressor** to predict scores on a scale of `0.0` to `10.0`. Below are the empirically measured calibration metrics:

| Metric | Measured Value | Target Standard | Status |
| :--- | :--- | :--- | :--- |
| **Score Prediction Accuracy** | **95.63%** | &ge; 90.0% | `PASSED` (Optimal) |
| **Mean Absolute Error (MAE)** | **0.437 marks** | &le; 0.750 marks | `EXCELLENT` |
| **Mean Squared Error (MSE)** | **0.258** | &le; 0.500 | `EXCELLENT` |
| **Root Mean Sq. Error (RMSE)** | **0.508** | &le; 0.700 | `EXCELLENT` |
| **Coefficient of Determination ($R^2$)** | **0.970** | &ge; 0.900 | `EXCELLENT` |
| **Letter Grade Match Accuracy** | **72.73%** | &ge; 70.0% | `PASSED` |

> [!NOTE]  
> *Demonstration accuracy metrics are derived from the standardized multi-level student benchmark calibration dataset.*

---

## 🧠 2. Feature Importance Breakdown (Random Forest Regressor)

The evaluation engine extracts **8 normalized feature vectors** to compute final score predictions:

```mermaid
pie title Feature Weight Distribution in Scoring Engine
    "TF-IDF Cosine Similarity" : 20.39
    "Domain Relevance Score" : 17.31
    "NLP Concept Coverage" : 15.27
    "Completeness Score" : 12.89
    "SBERT Dense Cosine" : 12.74
    "Keyword Coverage" : 12.59
    "Word Count Factor" : 7.47
    "Hybrid OCR Quality" : 1.35
```

| Feature Name | Description | Weight / Importance | Impact |
| :--- | :--- | :--- | :--- |
| `tfidf_similarity` | N-gram term frequency lexical match with model paper | **20.39%** (0.2039) | High |
| `relevance_score` | Contextual relevance to question paper prompt | **17.31%** (0.1731) | High |
| `concept_coverage` | Extraction of required core domain concepts | **15.27%** (0.1527) | High |
| `completeness_score` | Multi-section elaboration depth & coverage | **12.89%** (0.1289) | Medium-High |
| `sbert_similarity` | Dense vector embedding cosine similarity (`all-MiniLM-L6-v2`) | **12.74%** (0.1274) | Medium-High |
| `keyword_coverage` | Preserved technical keywords from model benchmark | **12.59%** (0.1259) | Medium-High |
| `word_count_factor` | Length & proportional answer volume ratio | **7.47%** (0.0747) | Medium |
| `ocr_quality` | Hybrid OCR character confidence (PyMuPDF / Tesseract) | **1.35%** (0.0135) | Standard |

---

## 🧪 3. Complete Test Execution Results

### 3.1. System Pipeline Tests (`test_full_system.py`)
- **Total Tests Ran**: `9`
- **Result**: `OK` (100% Passed)
- **Execution Time**: `39.9s`
- **Components Verified**:
  - ✅ Database Schema & PRAGMA Foreign Keys
  - ✅ PyMuPDF / Hybrid OCR Text Extraction
  - ✅ SBERT Dense Embedding Vector Generation
  - ✅ Feature Extraction Pipeline
  - ✅ Random Forest Model Training & Inference Persistence (`rf_evaluator.joblib`)
  - ✅ End-to-End Single & Batch Script Evaluation

### 3.2. Web Server & Security Tests (`test_web_pages.py`)
- **Total Endpoints Tested**: `12`
- **Result**: `12 / 12 PASSED` (100%)

| Status | Endpoint | Description / Verification |
| :---: | :--- | :--- |
| `PASS` | `GET /` | Home Page loaded with interactive evaluation engine visual |
| `PASS` | `GET /about` | About Us system overview loaded |
| `PASS` | `GET /support` | Help & documentation portal active |
| `PASS` | `GET /settings` | System configuration settings page operational |
| `PASS` | `POST /auth/register` | Teacher user registration pipeline active |
| `PASS` | `POST /auth/login` | Teacher authentication & session generation |
| `PASS` | `GET /teacher/dashboard` | Teacher dashboard with paper upload controls |
| `PASS` | `BLOCK /teacher/*` | **Security Guard**: Unauthorized / Student access to teacher portal strictly blocked |
| `PASS` | `GET /student/results` | **Student Read-Only Portal**: Published results list viewable by students |
| `PASS` | `GET /student/verify` | **Result Verification Portal**: USN + CAPTCHA verification page loaded |
| `PASS` | `GET /student/lookup` | Student transcript lookup form rendered cleanly |
| `PASS` | `GET /toggle-theme` | Dark / Light appearance theme switcher functioning |

---

## 🔒 4. Access Control & Student Security Audit

1. **Student Read-Only Portal (`/student/results`)**:
   - Students can view published evaluation transcripts, scores, grades, and feedback without edit or upload access.
2. **Result Verification Portal (`/student/verify`)**:
   - Secure verification requiring USN, Subject, and server-side CAPTCHA image validation.
3. **Teacher Portal Protection (`@teacher_bp.before_request`)**:
   - Blueprint-level security hook prevents students or unauthenticated users from accessing `/teacher/dashboard` or any `/teacher/*` route. Unauthorized attempts trigger an immediate redirect with an access restriction alert.

---
*Report generated automatically by the AI-Powered AnswerSheet Evaluation System Test Suite.*
