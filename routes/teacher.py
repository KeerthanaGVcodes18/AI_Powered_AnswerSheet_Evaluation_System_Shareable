import re
import uuid
from pathlib import Path
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, jsonify
from werkzeug.utils import secure_filename

from config import Config
from database import (
    add_question_paper, get_question_paper_by_subject,
    add_model_paper, get_model_paper_by_subject,
    add_student_script, get_student_scripts,
    get_student_scripts_with_results,
    get_user_by_id
)
from routes.auth import teacher_required
from evaluator.pipeline import evaluate_batch, evaluate_single_script

teacher_bp = Blueprint('teacher', __name__, url_prefix='/teacher')


@teacher_bp.before_request
def restrict_teacher_portal():
    """Blueprint-level security check ensuring students cannot access or view teacher portal routes."""
    if 'user_id' not in session:
        flash('Please log in as a teacher to access the Teacher Portal.', 'warning')
        return redirect(url_for('auth.login', next=request.url))
    if session.get('role') != 'teacher':
        flash('Access Restricted: Students are not authorized to view the Teacher Portal.', 'danger')
        return redirect(url_for('home'))



def allowed_file(filename):
    """Check if uploaded file has a valid allowed extension (.pdf)."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def clean_extracted_name(name_part):
    """Clean raw name string extracted from filename by stripping noise prefixes, descriptors, and numbers."""
    if not name_part:
        return ""
    # Remove hex UUID prefixes if present e.g. 04710b9c_
    s = re.sub(r'^[0-9a-fA-F]{8}[_-]', '', name_part)
    # Remove leading index numbers e.g. 03_ or 01-
    s = re.sub(r'^\d{1,3}[_-]', '', s)
    
    # Replace underscores and hyphens with spaces BEFORE descriptor regex
    s = s.replace('_', ' ').replace('-', ' ')

    # Descriptor noise words (case-insensitive)
    descriptors = [
        r'\bAverage\b', r'\bGood\b', r'\bWeak\b', r'\bPoor\b', r'\bExcellent\b',
        r'\bDifferent\s+Handwriting\b', r'\bHandwriting\b',
        r'\bShort\b', r'\bLong\b', r'\bFull\b', r'\bScript\b', r'\bAnswersheet\b',
        r'\bAnswer\s+Sheet\b', r'\bSheet\b', r'\bPaper\b', r'\bExam\b',
        r'\bCopy\b', r'\bFinal\b', r'\bVersion\b', r'\bPdf\b'
    ]
    for desc in descriptors:
        s = re.sub(desc, '', s, flags=re.IGNORECASE)
    
    # Remove trailing isolated digits e.g. 1, 2
    s = re.sub(r'\s+\d{1,2}$', '', s)
    
    # Normalize spaces
    s = re.sub(r'\s+', ' ', s).strip()
    return s.title()


def parse_student_info(filename, filepath=None, mapping=None, file_index=0):
    """
    Extract a sensible student name and USN from the uploaded filename, PDF text, database registry, or mapping text/list.
    Automatically maps filenames like:
      - 03_Student_05_Average_1BG23AI005.pdf -> Name: Student 05, USN: 1BG23AI005
      - 1BC21CS001_Rahul_Sharma.pdf          -> Name: Rahul Sharma, USN: 1BC21CS001
      - Student_02_Different_Handwriting.pdf -> Name: Student 02, USN: USN-002
      - 1BC21CS001.pdf                       -> Name: [DB/PDF/Student 01], USN: 1BC21CS001
    """
    base_name = Path(filename).stem
    
    # 0. Check custom mapping list / dict if provided
    if mapping:
        # Check index-based mapping (order of uploaded files vs lines in mapping text box)
        if isinstance(mapping, list) and 0 <= file_index < len(mapping):
            m_item = mapping[file_index]
            if isinstance(m_item, dict):
                mapped_usn = m_item.get('usn')
                mapped_name = m_item.get('name')
                if mapped_usn and mapped_name:
                    return mapped_name.strip().title(), mapped_usn.strip().upper()
        # Check key-based dictionary mapping
        elif isinstance(mapping, dict):
            for k, v in mapping.items():
                if k.lower() in base_name.lower() or base_name.lower() in k.lower():
                    return v.get('name', base_name).strip().title(), v.get('usn', 'USN-000').strip().upper()

    try:
        from database import get_user_by_usn, get_user_by_name
    except ImportError:
        get_user_by_usn = None
        get_user_by_name = None

    extracted_usn = None
    extracted_name = None

    # 1. Standard University USN Pattern (e.g. 1BC21CS001, 1MS21CS045, 4NI19IS022, 1MS22CS401, 2SD20AI045, 1BG23AI005)
    univ_pattern = r'([1-4][A-Za-z]{2}\d{2}[A-Za-z]{2,3}\d{2,4})'
    match_univ = re.search(univ_pattern, base_name, re.IGNORECASE)
    if match_univ:
        extracted_usn = match_univ.group(1).upper()
        name_part = re.sub(univ_pattern, '', base_name, flags=re.IGNORECASE)
        clean_name = clean_extracted_name(name_part)
        if clean_name:
            extracted_name = clean_name
        elif get_user_by_usn:
            user = get_user_by_usn(extracted_usn)
            if user and user.get('name'):
                extracted_name = user['name']

    # 2. Explicit USN prefix (e.g. USN_105_Vikas, USN-045_John)
    if not extracted_usn:
        usn_pref_match = re.search(r'USN[-_]?([A-Za-z0-9]+)', base_name, re.IGNORECASE)
        if usn_pref_match:
            usn_val = usn_pref_match.group(1).upper()
            extracted_usn = f"USN-{usn_val}" if not usn_val.startswith("USN") else usn_val
            name_part = re.sub(r'USN[-_]?[A-Za-z0-9]+', '', base_name, flags=re.IGNORECASE)
            clean_name = clean_extracted_name(name_part)
            if clean_name:
                extracted_name = clean_name

    # 3. Roll No / Branch pattern (e.g. 21CS045_Vikas, 20EC012)
    if not extracted_usn:
        roll_pattern = r'(\d{2}[A-Za-z]{2,3}\d{2,4})'
        roll_match = re.search(roll_pattern, base_name, re.IGNORECASE)
        if roll_match:
            extracted_usn = roll_match.group(1).upper()
            name_part = re.sub(roll_pattern, '', base_name, flags=re.IGNORECASE)
            clean_name = clean_extracted_name(name_part)
            if clean_name:
                extracted_name = clean_name

    # 4. Student Name & Number pattern (e.g. Student_05_Different_Handwriting.pdf or Student_02.pdf)
    num_match = re.search(r'Student[\s_\-]*(\d+)', base_name, re.IGNORECASE)
    if num_match:
        student_num = int(num_match.group(1))
        if not extracted_name:
            clean_name = clean_extracted_name(base_name)
            extracted_name = clean_name if clean_name else f"Student {student_num:02d}"
        if not extracted_usn:
            extracted_usn = f"USN-{student_num:03d}"

    # 5. Check PDF first page text if USN or Name is still missing and filepath exists
    if (not extracted_usn or not extracted_name) and filepath and Path(filepath).exists():
        try:
            import fitz
            doc = fitz.open(filepath)
            if len(doc) > 0:
                first_page_text = doc[0].get_text()
                if not extracted_usn:
                    match_usn_text = re.search(r'USN\s*[:=\-]\s*([1-4A-Za-z0-9\-_]+)', first_page_text, re.IGNORECASE)
                    if match_usn_text:
                        extracted_usn = match_usn_text.group(1).upper()
                if not extracted_name:
                    match_name_text = re.search(r'(?:Name|Student\s*Name)\s*[:=\-]\s*([A-Za-z\s\.\,\'\-]+)', first_page_text, re.IGNORECASE)
                    if match_name_text:
                        extracted_name = match_name_text.group(1).strip().title()
            doc.close()
        except Exception:
            pass

    # 6. Database lookup for missing name/USN cross-referencing
    if extracted_usn and not extracted_name and get_user_by_usn:
        user = get_user_by_usn(extracted_usn)
        if user and user.get('name'):
            extracted_name = user['name']

    clean_base = clean_extracted_name(base_name)
    if clean_base and not extracted_usn and get_user_by_name:
        user = get_user_by_name(clean_base)
        if user and user.get('usn'):
            extracted_usn = user['usn']
            if not extracted_name:
                extracted_name = user['name']

    # 7. Final sensible fallbacks
    if not extracted_name:
        if clean_base and clean_base.upper() != extracted_usn and not clean_base.lower().startswith("student"):
            extracted_name = clean_base
        elif extracted_usn and len(extracted_usn) >= 3 and extracted_usn[-3:].isdigit():
            idx_num = int(extracted_usn[-3:])
            extracted_name = f"Student {idx_num:02d}"
        elif extracted_usn:
            extracted_name = f"Student ({extracted_usn})"
        else:
            extracted_name = clean_base if clean_base else f"Student Script {file_index + 1}"

    if not extracted_usn:
        extracted_usn = f"USN-{(file_index + 1):03d}"

    return extracted_name.strip().title(), extracted_usn.strip().upper()




@teacher_bp.route('/')
@teacher_bp.route('/dashboard')
@teacher_required
def dashboard():
    """Teacher dashboard displaying paper status, student scripts list, and upload controls."""
    from database import get_latest_subject
    subject = request.args.get('subject', '').strip()
    
    if not subject:
        subject = session.get('active_subject', '')
    if not subject:
        subject = get_latest_subject() or ''

    # Handle persistent maximum marks setting
    max_marks_arg = request.args.get('maximum_marks')
    if max_marks_arg:
        try:
            session['maximum_marks'] = float(max_marks_arg)
        except ValueError:
            pass
    maximum_marks = float(session.get('maximum_marks', 10.0))

    if subject:
        session['active_subject'] = subject
        question_paper = get_question_paper_by_subject(subject)
        model_paper = get_model_paper_by_subject(subject)
        student_scripts = get_student_scripts_with_results(subject)
    else:
        question_paper = None
        model_paper = None
        student_scripts = get_student_scripts_with_results(None)
    
    # Count stats
    total_scripts = len(student_scripts)
    queued_count = sum(1 for s in student_scripts if s['status'] == 'QUEUED')
    processing_count = sum(1 for s in student_scripts if s['status'] == 'PROCESSING')
    completed_count = sum(1 for s in student_scripts if s['status'] == 'COMPLETED')
    failed_count = sum(1 for s in student_scripts if s['status'] == 'FAILED')

    return render_template(
        'teacher/dashboard.html',
        subject=subject,
        question_paper=question_paper,
        model_paper=model_paper,
        student_scripts=student_scripts,
        total_scripts=total_scripts,
        queued_count=queued_count,
        processing_count=processing_count,
        completed_count=completed_count,
        failed_count=failed_count,
        maximum_marks=maximum_marks
    )


@teacher_bp.route('/evaluate-batch', methods=['POST'])
@teacher_required
def run_batch_evaluation():
    """Trigger complete automated evaluation pipeline for all queued student scripts in the subject."""
    subject = request.form.get('subject', '').strip()
    if not subject:
        flash('Please select or specify a Subject Name before evaluating.', 'warning')
        return redirect(url_for('teacher.dashboard'))

    max_marks_form = request.form.get('maximum_marks')
    if max_marks_form:
        try:
            session['maximum_marks'] = float(max_marks_form)
        except ValueError:
            pass
    max_marks = float(session.get('maximum_marks', 10.0))

    qp = get_question_paper_by_subject(subject)
    mp = get_model_paper_by_subject(subject)

    if not mp:
        flash(f'Warning: No Model Answer Paper uploaded for "{subject}". Evaluation will proceed with direct text analysis.', 'warning')

    import threading
    threading.Thread(target=evaluate_batch, kwargs={'subject': subject, 'maximum_marks': max_marks}, daemon=True).start()

    flash(
        f"⚡ Live evaluation initiated for '{subject}' (Max Marks: {max_marks})! Student scripts will be evaluated 1-by-1 sequentially in real-time.",
        'success'
    )
    return redirect(url_for('teacher.dashboard', subject=subject))


@teacher_bp.route('/evaluate/<int:script_id>', methods=['POST'])
@teacher_required
def run_single_evaluation(script_id):
    """Trigger evaluation for a single specific student script."""
    subject = request.form.get('subject', '').strip()
    max_marks_form = request.form.get('maximum_marks')
    if max_marks_form:
        try:
            session['maximum_marks'] = float(max_marks_form)
        except ValueError:
            pass
    max_marks = float(session.get('maximum_marks', 10.0))
    
    from database import get_question_paper_by_subject, get_model_paper_by_subject, get_student_script_by_id
    from evaluator.pipeline import extract_paper_text

    script = get_student_script_by_id(script_id)
    if not subject and script:
        subject = script.get('subject', '')

    qp = get_question_paper_by_subject(subject) if subject else None
    mp = get_model_paper_by_subject(subject) if subject else None

    q_text = extract_paper_text(qp['filepath']) if qp else ""
    m_text = extract_paper_text(mp['filepath']) if mp else ""

    res = evaluate_single_script(
        script_id=script_id,
        question_text=q_text,
        model_text=m_text,
        maximum_marks=max_marks
    )

    if res['success']:
        flash(f"Evaluated {res['student_name']}: Score {res['score']}/{max_marks} (Grade: {res['grade']})", 'success')
    else:
        flash(f"Evaluation failed for {res['student_name']}: {res.get('error')}", 'danger')

    return redirect(url_for('teacher.dashboard', subject=subject if subject else ''))



@teacher_bp.route('/upload/question-paper', methods=['POST'])
@teacher_required
def upload_question_paper():
    """Handle Question Paper PDF upload."""
    subject = request.form.get('subject', '').strip()
    if not subject:
        flash('Please enter a Subject Name for the Question Paper.', 'danger')
        return redirect(url_for('teacher.dashboard'))

    session['active_subject'] = subject
    file = request.files.get('question_paper')

    if not file or file.filename == '':
        flash('Please select a Question Paper PDF to upload.', 'danger')
        return redirect(url_for('teacher.dashboard', subject=subject))

    if not allowed_file(file.filename):
        flash('Invalid file format. Only .pdf files are permitted.', 'danger')
        return redirect(url_for('teacher.dashboard', subject=subject))

    # Secure file save
    orig_filename = secure_filename(file.filename)
    safe_filename = f"{session['user_id']}_{secure_filename(subject)}_{orig_filename}"
    save_path = Config.QUESTION_PAPERS_DIR / safe_filename

    try:
        file.save(save_path)
        add_question_paper(
            teacher_id=session['user_id'],
            subject=subject,
            filename=orig_filename,
            filepath=save_path
        )
        flash(f'Question Paper for "{subject}" uploaded successfully!', 'success')
    except Exception as e:
        flash(f'Failed to upload Question Paper: {str(e)}', 'danger')

    return redirect(url_for('teacher.dashboard', subject=subject))


@teacher_bp.route('/upload/model-paper', methods=['POST'])
@teacher_required
def upload_model_paper():
    """Handle Model Paper PDF upload."""
    subject = request.form.get('subject', '').strip()
    if not subject:
        flash('Please enter a Subject Name for the Model Answer Paper.', 'danger')
        return redirect(url_for('teacher.dashboard'))

    session['active_subject'] = subject
    file = request.files.get('model_paper')

    if not file or file.filename == '':
        flash('Please select a Model Paper PDF to upload.', 'danger')
        return redirect(url_for('teacher.dashboard', subject=subject))

    if not allowed_file(file.filename):
        flash('Invalid file format. Only .pdf files are permitted.', 'danger')
        return redirect(url_for('teacher.dashboard', subject=subject))

    # Secure file save
    orig_filename = secure_filename(file.filename)
    safe_filename = f"{session['user_id']}_{secure_filename(subject)}_{orig_filename}"
    save_path = Config.MODEL_PAPERS_DIR / safe_filename

    try:
        file.save(save_path)
        add_model_paper(
            teacher_id=session['user_id'],
            subject=subject,
            filename=orig_filename,
            filepath=save_path
        )
        flash(f'Model Answer Paper for "{subject}" uploaded successfully!', 'success')
    except Exception as e:
        flash(f'Failed to upload Model Paper: {str(e)}', 'danger')

    return redirect(url_for('teacher.dashboard', subject=subject))


@teacher_bp.route('/upload/student-scripts', methods=['POST'])
@teacher_required
def upload_student_scripts():
    """Handle bulk student answer script PDF uploads with automatic USN & Student Name extraction."""
    subject = request.form.get('subject', '').strip()
    if not subject:
        flash('Please enter a Subject Name before uploading student answer sheets.', 'danger')
        return redirect(url_for('teacher.dashboard'))

    session['active_subject'] = subject

    files = request.files.getlist('student_scripts')

    if not files or len(files) == 0 or (len(files) == 1 and files[0].filename == ''):
        flash('Please select at least one student answer sheet PDF to upload.', 'danger')
        return redirect(url_for('teacher.dashboard', subject=subject))

    # Parse optional USN mapping if provided
    mapping_text = request.form.get('usn_mapping', '').strip()
    mapping_list = []
    if mapping_text:
        for line in mapping_text.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',') if p.strip()]
            if len(parts) == 1:
                mapping_list.append({'usn': parts[0].upper(), 'name': f"Student ({parts[0].upper()})"})
            elif len(parts) == 2:
                # Format: USN, Student Name OR Name, USN
                if re.match(r'^[0-9A-Z]', parts[0], re.I) and any(c.isdigit() for c in parts[0]):
                    mapping_list.append({'usn': parts[0].upper(), 'name': parts[1].title()})
                else:
                    mapping_list.append({'usn': parts[1].upper(), 'name': parts[0].title()})
            elif len(parts) >= 3:
                # Format: filename, USN, Student Name
                mapping_list.append({'filename': parts[0], 'usn': parts[1].upper(), 'name': parts[2].title()})

    uploaded_count = 0
    errors = []

    for file in files:
        if file and file.filename != '':
            if not allowed_file(file.filename):
                errors.append(f"'{file.filename}' skipped: not a valid PDF file.")
                continue

            orig_filename = secure_filename(file.filename)
            unique_name = f"{uuid.uuid4().hex[:8]}_{orig_filename}"
            save_path = Config.STUDENT_SCRIPTS_DIR / unique_name

            try:
                file.save(save_path)
                student_name, usn = parse_student_info(orig_filename, filepath=save_path, mapping=mapping_list, file_index=uploaded_count)
                
                add_student_script(
                    student_name=student_name,
                    usn=usn,
                    subject=subject,
                    filename=orig_filename,
                    filepath=save_path
                )
                uploaded_count += 1
            except Exception as e:
                errors.append(f"Failed to save '{orig_filename}': {str(e)}")

    if uploaded_count > 0:
        flash(f"Successfully uploaded {uploaded_count} student answer script(s) for '{subject}'! Set Maximum Marks and click 'Evaluate Queued Scripts' to begin evaluation.", 'success')
            
    if errors:
        flash('; '.join(errors), 'warning')

    return redirect(url_for('teacher.dashboard', subject=subject))





@teacher_bp.route('/edit-student/<int:script_id>', methods=['POST'])
@teacher_required
def edit_student_info(script_id):
    """Update student name and USN for an existing answer sheet."""
    subject = request.form.get('subject', '').strip()
    student_name = request.form.get('student_name', '').strip()
    usn = request.form.get('usn', '').strip().upper()
    
    from database import update_student_script_info
    if not usn or not student_name:
        flash('Both Student Name and USN are required.', 'danger')
        return redirect(url_for('teacher.dashboard', subject=subject))
        
    try:
        update_student_script_info(script_id, student_name, usn)
        flash(f"Student details updated successfully: {student_name} ({usn})", 'success')
    except Exception as e:
        flash(f"Failed to update student details: {str(e)}", 'danger')
        
    return redirect(url_for('teacher.dashboard', subject=subject))


@teacher_bp.route('/delete-script/<int:script_id>', methods=['POST'])
@teacher_required
def delete_script(script_id):
    """Delete a student answer script submission."""
    subject = request.form.get('subject', '').strip()
    from database import delete_student_script_by_id
    try:
        delete_student_script_by_id(script_id)
        flash('Student answer script removed successfully.', 'info')
    except Exception as e:
        flash(f"Failed to delete answer script: {str(e)}", 'danger')
    return redirect(url_for('teacher.dashboard', subject=subject))


@teacher_bp.route('/clear-all', methods=['POST'])
@teacher_required
def clear_all_scripts():
    """Clear all queued, processing, or completed student answer scripts and evaluation records."""
    subject = request.form.get('subject', '').strip()
    from database import clear_all_evaluation_data
    try:
        clear_all_evaluation_data(subject if subject else None)
        flash('All test cases and evaluation records cleared successfully. Ready for fresh evaluation!', 'success')
    except Exception as e:
        flash(f"Failed to clear evaluation data: {str(e)}", 'danger')
    return redirect(url_for('teacher.dashboard', subject=subject))


@teacher_bp.route('/api/status')
@teacher_required
def api_status():
    """Return JSON status of all student scripts for live AJAX polling without page refreshes."""
    from database import get_student_scripts_with_results, get_latest_subject
    subject = request.args.get('subject', '').strip()
    if not subject:
        subject = session.get('active_subject', '') or get_latest_subject() or ''
        
    student_scripts = get_student_scripts_with_results(subject if subject else None)
    
    total_scripts = len(student_scripts)
    queued_count = sum(1 for s in student_scripts if s['status'] == 'QUEUED')
    processing_count = sum(1 for s in student_scripts if s['status'] == 'PROCESSING')
    completed_count = sum(1 for s in student_scripts if s['status'] == 'COMPLETED')
    failed_count = sum(1 for s in student_scripts if s['status'] == 'FAILED')

    script_data = []
    for s in student_scripts:
        script_data.append({
            'id': s['id'],
            'student_name': s['student_name'],
            'usn': s['usn'],
            'filename': s['filename'],
            'status': s['status'],
            'current_stage': s.get('current_stage', s['status']),
            'score': s['score'],
            'maximum_marks': s['maximum_marks'] or 10.0,
            'grade': s['grade'],
            'feedback': s['feedback'],
            'error_message': s.get('error_message')
        })

    return jsonify({
        'success': True,
        'subject': subject,
        'total_scripts': total_scripts,
        'queued_count': queued_count,
        'processing_count': processing_count,
        'completed_count': completed_count,
        'failed_count': failed_count,
        'scripts': script_data
    })
