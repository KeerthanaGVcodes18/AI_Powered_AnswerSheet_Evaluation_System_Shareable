import sqlite3
import logging
from config import Config

logger = logging.getLogger(__name__)

def get_db_connection():
    """Create and return a connection to the SQLite database with row factory enabled."""
    conn = sqlite3.connect(Config.DATABASE_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_db():
    """Initialize SQLite database and create tables if they do not exist."""
    Config.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            usn TEXT UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('teacher', 'student')),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS question_papers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            teacher_id INTEGER NOT NULL,
            subject TEXT NOT NULL,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (teacher_id) REFERENCES users (id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS model_papers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            teacher_id INTEGER NOT NULL,
            subject TEXT NOT NULL,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (teacher_id) REFERENCES users (id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS student_scripts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_name TEXT NOT NULL,
            usn TEXT NOT NULL,
            subject TEXT NOT NULL,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            status TEXT DEFAULT 'QUEUED' CHECK(status IN ('QUEUED', 'PROCESSING', 'COMPLETED', 'FAILED')),
            current_stage TEXT DEFAULT 'QUEUED',
            uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_script_id INTEGER NOT NULL UNIQUE,
            extracted_text TEXT,
            ocr_used TEXT,
            ocr_quality REAL DEFAULT 0.0,
            similarity_score REAL DEFAULT 0.0,
            feature_data TEXT,
            predicted_score REAL DEFAULT 0.0,
            grade TEXT,
            feedback TEXT,
            status TEXT DEFAULT 'QUEUED',
            error_message TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (student_script_id) REFERENCES student_scripts (id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_script_id INTEGER NOT NULL UNIQUE,
            student_name TEXT NOT NULL,
            usn TEXT NOT NULL,
            subject TEXT NOT NULL,
            score REAL NOT NULL,
            maximum_marks REAL NOT NULL DEFAULT 10.0,
            grade TEXT NOT NULL,
            feedback TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (student_script_id) REFERENCES student_scripts (id) ON DELETE CASCADE
        );

        CREATE UNIQUE INDEX IF NOT EXISTS idx_evaluations_script ON evaluations(student_script_id);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_results_script ON results(student_script_id);
    """)
    
    # Safe migration for existing installations
    try:
        cursor.execute("ALTER TABLE student_scripts ADD COLUMN current_stage TEXT DEFAULT 'QUEUED'")
    except sqlite3.OperationalError:
        pass

    conn.commit()
    conn.close()
    logger.info("SQLite database verified and initialized successfully.")


# ---------------------------------------------------------
# Database Helper Functions (Parameterized & Safe)
# ---------------------------------------------------------

def execute_query(query, params=(), fetch_one=False, fetch_all=False, commit=False):
    """Execute a parameterized SQL query safely."""
    conn = get_db_connection()
    cursor = conn.cursor()
    result = None
    try:
        cursor.execute(query, params)
        if commit:
            conn.commit()
            result = cursor.lastrowid
        elif fetch_one:
            row = cursor.fetchone()
            result = dict(row) if row else None
        elif fetch_all:
            rows = cursor.fetchall()
            result = [dict(row) for row in rows]
    except sqlite3.Error as e:
        logger.error(f"Database error executing query: {e}")
        raise
    finally:
        conn.close()
    return result


# --- User Queries ---

def create_user(name, email, password_hash, role, usn=None):
    """Insert a new user (teacher or student)."""
    query = """
        INSERT INTO users (name, email, password_hash, role, usn)
        VALUES (?, ?, ?, ?, ?)
    """
    return execute_query(query, (name, email.lower().strip(), password_hash, role, usn), commit=True)

def get_user_by_email(email):
    """Retrieve user record by email."""
    query = "SELECT * FROM users WHERE email = ?"
    return execute_query(query, (email.lower().strip(),), fetch_one=True)

def get_user_by_id(user_id):
    """Retrieve user record by ID."""
    query = "SELECT * FROM users WHERE id = ?"
    return execute_query(query, (user_id,), fetch_one=True)

def get_user_by_usn(usn):
    """Retrieve student user by USN."""
    query = "SELECT * FROM users WHERE usn = ?"
    return execute_query(query, (usn.upper().strip(),), fetch_one=True)

def get_user_by_name(name):
    """Retrieve user record by student or teacher name."""
    query = "SELECT * FROM users WHERE LOWER(name) = LOWER(?)"
    return execute_query(query, (name.strip(),), fetch_one=True)

def update_user_password(user_id, password_hash):
    """Update user password by user ID."""
    query = "UPDATE users SET password_hash = ? WHERE id = ?"
    return execute_query(query, (password_hash, user_id), commit=True)

def update_user_password_by_email(email, password_hash):
    """Update user password by email address."""
    query = "UPDATE users SET password_hash = ? WHERE email = ?"
    return execute_query(query, (password_hash, email.lower().strip()), commit=True)

def delete_user_by_id(user_id):
    """Permanently delete user account by ID."""
    query = "DELETE FROM users WHERE id = ?"
    return execute_query(query, (user_id,), commit=True)


# --- Question & Model Paper Queries ---

def add_question_paper(teacher_id, subject, filename, filepath):
    """Save an uploaded question paper metadata."""
    query = """
        INSERT INTO question_papers (teacher_id, subject, filename, filepath)
        VALUES (?, ?, ?, ?)
    """
    return execute_query(query, (teacher_id, subject.strip(), filename, str(filepath)), commit=True)

def get_question_paper_by_subject(subject):
    """Retrieve latest question paper for a given subject."""
    if not subject:
        return None
    query = "SELECT * FROM question_papers WHERE LOWER(TRIM(subject)) = LOWER(TRIM(?)) ORDER BY id DESC LIMIT 1"
    return execute_query(query, (subject.strip(),), fetch_one=True)

def add_model_paper(teacher_id, subject, filename, filepath):
    """Save an uploaded model answer paper metadata."""
    query = """
        INSERT INTO model_papers (teacher_id, subject, filename, filepath)
        VALUES (?, ?, ?, ?)
    """
    return execute_query(query, (teacher_id, subject.strip(), filename, str(filepath)), commit=True)

def get_model_paper_by_subject(subject):
    """Retrieve latest model paper for a given subject."""
    if not subject:
        return None
    query = "SELECT * FROM model_papers WHERE LOWER(TRIM(subject)) = LOWER(TRIM(?)) ORDER BY id DESC LIMIT 1"
    return execute_query(query, (subject.strip(),), fetch_one=True)

def get_latest_subject():
    """Retrieve the most recently uploaded subject across question papers, model papers, or student scripts."""
    query = """
        SELECT subject FROM (
            SELECT subject, id FROM question_papers
            UNION ALL
            SELECT subject, id FROM model_papers
            UNION ALL
            SELECT subject, id FROM student_scripts
        ) ORDER BY id DESC LIMIT 1
    """
    res = execute_query(query, fetch_one=True)
    return res['subject'] if res else None


# --- Student Script Queries ---

def add_student_script(student_name, usn, subject, filename, filepath):
    """Insert a student answer script submission."""
    query = """
        INSERT INTO student_scripts (student_name, usn, subject, filename, filepath, status, current_stage)
        VALUES (?, ?, ?, ?, ?, 'QUEUED', 'QUEUED')
    """
    return execute_query(query, (student_name.strip(), usn.upper().strip(), subject.strip(), filename, str(filepath)), commit=True)

def get_student_scripts(subject=None):
    """Fetch student scripts optionally filtered by subject."""
    if subject and subject.strip():
        query = "SELECT * FROM student_scripts WHERE LOWER(TRIM(subject)) = LOWER(TRIM(?)) ORDER BY id ASC"
        return execute_query(query, (subject.strip(),), fetch_all=True)
    query = "SELECT * FROM student_scripts ORDER BY id DESC"
    return execute_query(query, fetch_all=True)

def get_student_scripts_with_results(subject=None):
    """Fetch student scripts joined with their evaluation and results records."""
    query = """
        SELECT 
            s.id, s.student_name, s.usn, s.subject, s.filename, s.filepath, s.status, s.current_stage, s.uploaded_at,
            e.ocr_used, e.ocr_quality, e.similarity_score, e.error_message,
            r.score, r.maximum_marks, r.grade, r.feedback
        FROM student_scripts s
        LEFT JOIN evaluations e ON s.id = e.student_script_id
        LEFT JOIN results r ON s.id = r.student_script_id
    """
    if subject and subject.strip():
        query += " WHERE LOWER(TRIM(s.subject)) = LOWER(TRIM(?)) ORDER BY s.id ASC"
        return execute_query(query, (subject.strip(),), fetch_all=True)
    query += " ORDER BY s.id DESC"
    return execute_query(query, fetch_all=True)

def get_student_script_by_id(script_id):
    """Fetch single student script by ID."""
    query = "SELECT * FROM student_scripts WHERE id = ?"
    return execute_query(query, (script_id,), fetch_one=True)

def update_student_script_status(script_id, status):
    """Update processing status of a student script."""
    query = "UPDATE student_scripts SET status = ? WHERE id = ?"
    return execute_query(query, (status, script_id), commit=True)

def update_student_script_stage(script_id, current_stage, status=None):
    """Update processing stage and optionally overall status of a student script."""
    if status:
        query = "UPDATE student_scripts SET current_stage = ?, status = ? WHERE id = ?"
        return execute_query(query, (current_stage, status, script_id), commit=True)
    else:
        query = "UPDATE student_scripts SET current_stage = ? WHERE id = ?"
        return execute_query(query, (current_stage, script_id), commit=True)

def update_student_script_info(script_id, student_name, usn):
    """Update student name and USN in student_scripts and linked results."""
    clean_name = student_name.strip().title()
    clean_usn = usn.strip().upper()
    
    query_script = "UPDATE student_scripts SET student_name = ?, usn = ? WHERE id = ?"
    execute_query(query_script, (clean_name, clean_usn, script_id), commit=True)
    
    query_result = "UPDATE results SET student_name = ?, usn = ? WHERE student_script_id = ?"
    execute_query(query_result, (clean_name, clean_usn, script_id), commit=True)
    return True

def delete_student_script_by_id(script_id):
    """Delete a student script and its associated evaluation and results records."""
    execute_query("DELETE FROM results WHERE student_script_id = ?", (script_id,), commit=True)
    execute_query("DELETE FROM evaluations WHERE student_script_id = ?", (script_id,), commit=True)
    execute_query("DELETE FROM student_scripts WHERE id = ?", (script_id,), commit=True)
    return True


# --- Evaluation & Results Queries ---

def save_evaluation(student_script_id, extracted_text="", ocr_used=None, ocr_quality=0.0,
                    similarity_score=0.0, feature_data=None, predicted_score=0.0,
                    grade="", feedback="", status="COMPLETED", error_message=None):
    """Save or update student script evaluation record."""
    query = """
        INSERT INTO evaluations (
            student_script_id, extracted_text, ocr_used, ocr_quality,
            similarity_score, feature_data, predicted_score, grade, feedback, status, error_message
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(student_script_id) DO UPDATE SET
            extracted_text=excluded.extracted_text,
            ocr_used=excluded.ocr_used,
            ocr_quality=excluded.ocr_quality,
            similarity_score=excluded.similarity_score,
            feature_data=excluded.feature_data,
            predicted_score=excluded.predicted_score,
            grade=excluded.grade,
            feedback=excluded.feedback,
            status=excluded.status,
            error_message=excluded.error_message
    """
    return execute_query(query, (
        student_script_id, extracted_text, ocr_used, ocr_quality,
        similarity_score, feature_data, predicted_score, grade, feedback, status, error_message
    ), commit=True)

def save_result(student_script_id, student_name, usn, subject, score, maximum_marks=10.0, grade="", feedback=""):
    """Save or update finalized student result and synchronize student_scripts table."""
    clean_name = student_name.strip().title()
    clean_usn = usn.strip().upper()
    clean_subject = subject.strip()
    
    query = """
        INSERT INTO results (
            student_script_id, student_name, usn, subject, score, maximum_marks, grade, feedback
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(student_script_id) DO UPDATE SET
            student_name=excluded.student_name,
            usn=excluded.usn,
            subject=excluded.subject,
            score=excluded.score,
            maximum_marks=excluded.maximum_marks,
            grade=excluded.grade,
            feedback=excluded.feedback
    """
    execute_query(query, (
        student_script_id, clean_name, clean_usn, clean_subject,
        score, maximum_marks, grade, feedback
    ), commit=True)
    
    # Also update student_scripts table to maintain 100% data consistency
    query_script = "UPDATE student_scripts SET student_name = ?, usn = ? WHERE id = ?"
    execute_query(query_script, (clean_name, clean_usn, student_script_id), commit=True)
    return True

def get_result_by_usn_and_subject(usn, subject=None):
    """Retrieve result for student verification with case-insensitive, trimmed matching."""
    if not usn:
        return None
    clean_usn = usn.strip()
    if subject and subject.strip():
        clean_sub = subject.strip()
        query = """
            SELECT * FROM results 
            WHERE LOWER(TRIM(usn)) = LOWER(TRIM(?)) 
              AND LOWER(TRIM(subject)) = LOWER(TRIM(?)) 
            ORDER BY id DESC LIMIT 1
        """
        res = execute_query(query, (clean_usn, clean_sub), fetch_one=True)
        if res:
            return res
            
    # Fallback to lookup by USN only
    query_fallback = """
        SELECT * FROM results 
        WHERE LOWER(TRIM(usn)) = LOWER(TRIM(?)) 
        ORDER BY id DESC LIMIT 1
    """
    return execute_query(query_fallback, (clean_usn,), fetch_one=True)

def get_all_results():
    """Retrieve all student results."""
    query = "SELECT * FROM results ORDER BY id DESC"
    return execute_query(query, fetch_all=True)

def clear_all_evaluation_data(subject=None):
    """Clear all student scripts, evaluations, and results optionally for a specific subject."""
    if subject:
        sub = subject.strip()
        execute_query("DELETE FROM results WHERE subject = ?", (sub,), commit=True)
        execute_query("DELETE FROM evaluations WHERE student_script_id IN (SELECT id FROM student_scripts WHERE subject = ?)", (sub,), commit=True)
        execute_query("DELETE FROM student_scripts WHERE subject = ?", (sub,), commit=True)
    else:
        execute_query("DELETE FROM results", commit=True)
        execute_query("DELETE FROM evaluations", commit=True)
        execute_query("DELETE FROM student_scripts", commit=True)
    return True
