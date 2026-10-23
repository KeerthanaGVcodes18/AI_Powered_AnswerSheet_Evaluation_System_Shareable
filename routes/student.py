import random
import string
import io
import base64
from flask import Blueprint, render_template, request, redirect, url_for, flash, session
from PIL import Image, ImageDraw, ImageFont

from database import get_result_by_usn_and_subject, get_student_scripts, get_all_results

student_bp = Blueprint('student', __name__, url_prefix='/student')


def generate_captcha_text(length=5):
    """Generate a random alphanumeric string excluding ambiguous characters."""
    chars = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'
    return ''.join(random.choice(chars) for _ in range(length))


def generate_captcha_image(text):
    """Generate a CAPTCHA image with noise lines and return base64 encoded string."""
    width, height = 180, 60
    image = Image.new('RGB', (width, height), color=(245, 248, 252))
    draw = ImageDraw.Draw(image)

    # Add random background noise lines
    for _ in range(8):
        x1 = random.randint(0, width)
        y1 = random.randint(0, height)
        x2 = random.randint(0, width)
        y2 = random.randint(0, height)
        draw.line(((x1, y1), (x2, y2)), fill=(random.randint(180, 220), random.randint(180, 220), random.randint(220, 240)), width=2)

    # Add random dots
    for _ in range(100):
        x = random.randint(0, width)
        y = random.randint(0, height)
        draw.point((x, y), fill=(random.randint(100, 180), random.randint(100, 180), random.randint(150, 220)))

    # Draw text characters
    spacing = width // (len(text) + 1)
    for i, char in enumerate(text):
        x = (i + 1) * spacing - 10 + random.randint(-4, 4)
        y = random.randint(12, 20)
        # Fallback to default bitmap font if TTF isn't loaded
        draw.text((x, y), char, fill=(random.randint(15, 60), random.randint(40, 100), random.randint(120, 200)), font_size=24)

    # Save image to buffer
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    buffer.seek(0)
    img_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{img_b64}"


@student_bp.route('/')
@student_bp.route('/lookup', methods=['GET', 'POST'])
@student_bp.route('/verify', methods=['GET', 'POST'])
@student_bp.route('/verify-result', methods=['GET', 'POST'])
def lookup():
    """Student portal lookup handler with server-side CAPTCHA verification."""
    if request.method == 'POST':
        usn = request.form.get('usn', '').strip().upper()
        subject = request.form.get('subject', '').strip()
        user_captcha = request.form.get('captcha', '').strip().upper()
        expected_captcha = session.get('captcha_text', '').upper()

        # Validate inputs
        if not usn or not subject or not user_captcha:
            flash('Please fill in all fields (USN, Subject, and CAPTCHA).', 'danger')
            return redirect(url_for('student.lookup', usn=usn, subject=subject))

        # Validate CAPTCHA
        if user_captcha != expected_captcha:
            flash('Incorrect CAPTCHA code. Please try again.', 'danger')
            return redirect(url_for('student.lookup', usn=usn, subject=subject))

        # Query result from SQLite database
        result = get_result_by_usn_and_subject(usn, subject)
        
        if not result:
            flash(f'No evaluation result found for USN: {usn} in Subject: "{subject}". Please verify your details.', 'warning')
            return redirect(url_for('student.lookup', usn=usn, subject=subject))

        # Clear used CAPTCHA for security
        session.pop('captcha_text', None)

        return render_template('student/result.html', result=result)

    # GET request: generate fresh CAPTCHA
    captcha_text = generate_captcha_text()
    session['captcha_text'] = captcha_text
    captcha_img = generate_captcha_image(captcha_text)

    usn_preset = request.args.get('usn', '')
    subject_preset = request.args.get('subject', '')

    return render_template(
        'student/lookup.html',
        captcha_img=captcha_img,
        usn=usn_preset,
        subject=subject_preset
    )


@student_bp.route('/results')
@student_bp.route('/view')
def view_results():
    """Read-only student results portal view."""
    results = get_all_results()
    return render_template('student/view_results.html', results=results)


@student_bp.route('/verify-endpoint')
def verify():
    """Explicit named endpoint for url_for('student.verify')."""
    return redirect(url_for('student.lookup'))

