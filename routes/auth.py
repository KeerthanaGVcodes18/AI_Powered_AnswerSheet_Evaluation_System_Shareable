from functools import wraps
from flask import Blueprint, render_template, request, redirect, url_for, flash, session
from werkzeug.security import generate_password_hash, check_password_hash
from database import create_user, get_user_by_email, get_user_by_id, update_user_password, update_user_password_by_email, delete_user_by_id

auth_bp = Blueprint('auth', __name__, url_prefix='/auth')

# ---------------------------------------------------------
# Role-Based Access Decorators
# ---------------------------------------------------------

def login_required(f):
    """Decorator to enforce that a user is authenticated."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('auth.login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function

def teacher_required(f):
    """Decorator to enforce that the logged-in user has the 'teacher' role."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in as a teacher to access this page.', 'warning')
            return redirect(url_for('auth.login', next=request.url))
        if session.get('role') != 'teacher':
            flash('Access restricted: Teacher authorization required.', 'danger')
            return redirect(url_for('home'))
        return f(*args, **kwargs)
    return decorated_function

def student_required(f):
    """Decorator to enforce that the logged-in user has the 'student' role."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in as a student to access this page.', 'warning')
            return redirect(url_for('auth.login', next=request.url))
        if session.get('role') != 'student':
            flash('Access restricted: Student portal only.', 'danger')
            return redirect(url_for('home'))
        return f(*args, **kwargs)
    return decorated_function


# ---------------------------------------------------------
# Authentication Routes
# ---------------------------------------------------------

@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    """Teacher registration handler."""
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        role = 'teacher'  # Primary registration is for teachers

        # Validation
        if not name or not email or not password:
            flash('All fields are required.', 'danger')
            return render_template('register.html', name=name, email=email)
        
        if len(password) < 6:
            flash('Password must be at least 6 characters long.', 'danger')
            return render_template('register.html', name=name, email=email)

        if password != confirm_password:
            flash('Passwords do not match. Please try again.', 'danger')
            return render_template('register.html', name=name, email=email)

        # Check existing user
        existing_user = get_user_by_email(email)
        if existing_user:
            flash('An account with this email address already exists. Please log in.', 'warning')
            return redirect(url_for('auth.login'))

        # Secure password hashing with Werkzeug
        password_hash = generate_password_hash(password, method='scrypt')
        
        try:
            create_user(name=name, email=email, password_hash=password_hash, role=role)
            flash('Registration successful! You can now log in with your credentials.', 'success')
            return redirect(url_for('auth.login'))
        except Exception as e:
            flash(f'An error occurred during registration: {str(e)}', 'danger')
            return render_template('register.html', name=name, email=email)

    return render_template('register.html')


@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    """Teacher / User login handler."""
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        next_url = request.args.get('next')

        if not email or not password:
            flash('Please provide both email and password.', 'danger')
            return render_template('login.html', email=email)

        user = get_user_by_email(email)
        if not user or not check_password_hash(user['password_hash'], password):
            flash('Invalid email or password. Please check your credentials.', 'danger')
            return render_template('login.html', email=email)

        # Establish session
        session.clear()
        session['user_id'] = user['id']
        session['name'] = user['name']
        session['email'] = user['email']
        session['role'] = user['role']

        flash(f"Welcome back, {user['name']}!", 'success')
        
        if next_url and next_url.startswith('/'):
            return redirect(next_url)
        if user['role'] == 'teacher':
            return redirect(url_for('teacher.dashboard'))
        return redirect(url_for('home'))

    return render_template('login.html')


@auth_bp.route('/logout', methods=['GET', 'POST'])
def logout():
    """Log out current user and clear session."""
    session.clear()
    flash('You have been logged out successfully.', 'info')
    return redirect(url_for('auth.login'))


@auth_bp.route('/reset-password', methods=['GET', 'POST'])
def reset_password():
    """Handle password reset / change workflow."""
    is_logged_in = 'user_id' in session
    
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        current_password = request.form.get('current_password', '')
        new_password = request.form.get('new_password', '')
        confirm_password = request.form.get('confirm_password', '')
        
        # If logged in, use session email if not explicitly provided
        if is_logged_in and not email:
            email = session.get('email', '').strip().lower()
            
        if not email or not new_password or not confirm_password:
            flash('Please fill in all required fields.', 'danger')
            return render_template('reset_password.html', is_logged_in=is_logged_in, email=email)
            
        if len(new_password) < 6:
            flash('New password must be at least 6 characters long.', 'danger')
            return render_template('reset_password.html', is_logged_in=is_logged_in, email=email)
            
        if new_password != confirm_password:
            flash('New passwords do not match. Please re-enter.', 'danger')
            return render_template('reset_password.html', is_logged_in=is_logged_in, email=email)
            
        user = get_user_by_email(email)
        if not user:
            flash('No registered account found with that email address.', 'danger')
            return render_template('reset_password.html', is_logged_in=is_logged_in, email=email)
            
        # If logged in and current_password provided, verify it
        if is_logged_in and current_password:
            if not check_password_hash(user['password_hash'], current_password):
                flash('Current password verification failed. Please check your password.', 'danger')
                return render_template('reset_password.html', is_logged_in=is_logged_in, email=email)
                
        # Hash new password securely
        new_hash = generate_password_hash(new_password, method='scrypt')
        update_user_password(user['id'], new_hash)
        
        flash('Password successfully reset! You can now log in with your new password.', 'success')
        if is_logged_in:
            return redirect(url_for('settings'))
        return redirect(url_for('auth.login'))
        
    return render_template('reset_password.html', is_logged_in=is_logged_in, email=session.get('email', ''))


@auth_bp.route('/delete-account', methods=['GET', 'POST'])
def delete_account():
    """Handle secure user account deletion."""
    is_logged_in = 'user_id' in session
    user_id = session.get('user_id')
    user = get_user_by_id(user_id) if user_id else None
    
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirmation_text = request.form.get('confirmation_text', '').strip().upper()
        
        if is_logged_in and user:
            email = user['email']
            
        if not email or not password:
            flash('Please enter both your registered email and current password.', 'danger')
            return render_template('delete_account.html', is_logged_in=is_logged_in, email=email)
            
        target_user = get_user_by_email(email)
        if not target_user:
            flash('No registered account found with that email address.', 'danger')
            return render_template('delete_account.html', is_logged_in=is_logged_in, email=email)
            
        if not check_password_hash(target_user['password_hash'], password):
            flash('Password incorrect. Account deletion aborted.', 'danger')
            return render_template('delete_account.html', is_logged_in=is_logged_in, email=email)
            
        if confirmation_text != 'DELETE':
            flash('Please type DELETE in uppercase letters to confirm deletion.', 'warning')
            return render_template('delete_account.html', is_logged_in=is_logged_in, email=email)
            
        try:
            delete_user_by_id(target_user['id'])
            if is_logged_in and session.get('user_id') == target_user['id']:
                session.clear()
            flash('Your account has been permanently deleted.', 'info')
            return redirect(url_for('home'))
        except Exception as e:
            flash(f'An error occurred while deleting account: {str(e)}', 'danger')
            return render_template('delete_account.html', is_logged_in=is_logged_in, email=email)
            
    return render_template('delete_account.html', is_logged_in=is_logged_in, email=session.get('email', ''))
