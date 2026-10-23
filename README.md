# AI Powered Automated AnswerSheet Evaluation System

An intelligent, end-to-end evaluation system designed to automatically assess both **digital/typed** and **handwritten student answer sheets** using PyMuPDF, OpenCV, Hybrid OCR (Tesseract + EasyOCR), NLP concept extraction, Sentence-BERT semantic similarity, and Random Forest score regression.

---

## 🚀 How to Set Up and Run

### 1. Prerequisites
- **Python 3.9+** installed on your system.
- Optional: Tesseract OCR installed on system path for enhanced OCR accuracy on handwritten sheets.

### 2. Installation
Open terminal / command prompt in this directory and run:

`ash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
`

### 3. Launching the Application
Run the main application entry point:

`ash
python app.py
`

The application will start locally at **http://127.0.0.1:5000** and automatically open in your default browser!

---

## 💻 Features & Portals

### 👨‍🏫 Teacher Portal
- **Login / Register** teacher accounts.
- **Upload Question & Model Answer Papers** (PDF format).
- **Upload Student Answer Sheets** (Individual or Bulk zip/folder uploads).
- **Live Automated Multi-Stage Pipeline Evaluation**:
  1. PDF Ingestion & Classification (Digital vs Scanned)
  2. OpenCV Vision Preprocessing & Hybrid OCR
  3. NLP Keyword & Concept Collocation Extraction
  4. SBERT 384-dimensional Vector Embeddings
  5. Random Forest Score Regression & Letter Grading
  6. Detailed Local Feedback Generation
- **Subject Filtering, Editing, & Audit Logs**.

### 🎓 Student Portal
- Search and lookup evaluation results, score breakdowns, and feedback by **USN** or **Subject**.

---

## 📁 Project Structure

`
├── app.py                  # Flask Application Entry Point
├── config.py               # System Configurations & Paths
├── database.py             # SQLite Database Schema & Helpers
├── train_model.py          # Machine Learning Training Script
├── requirements.txt        # Python Dependencies
├── PROJECT_RULES.md        # Architectural & Tech Constraints
├── routes/                 # Flask Blueprints (auth, teacher, student)
├── evaluator/              # Core Evaluation Pipeline & NLP Engine
│   ├── ocr/                # OpenCV Image Processing & Hybrid OCR
│   └── ...                 # SBERT, Feature Extraction, Random Forest
├── data/                   # SQLite DB & Training Datasets
├── models/                 # Pre-trained ML Models (.joblib)
├── static/                 # Stylesheets & CSS Assets
├── templates/              # HTML Jinja2 Templates
└── uploads/                # Upload Directories for Papers & Scripts
`

---

## 🔒 Local & Offline Privacy Guarantee
All processing runs 100% locally on your machine. Zero external API calls, zero cloud dependencies.
