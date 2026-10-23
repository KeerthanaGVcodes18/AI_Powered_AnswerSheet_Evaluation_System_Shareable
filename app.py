import os
import sys
import logging
import threading
import webbrowser
from flask import Flask, render_template, session, request, redirect, url_for

from config import Config, ensure_directories
from database import init_db
from routes.auth import auth_bp
from routes.teacher import teacher_bp
from routes.student import student_bp

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def create_app():
    """Application factory for the Flask app."""
    # Ensure all directories exist
    ensure_directories()
    
    # Initialize SQLite database
    init_db()
    
    app = Flask(__name__)
    app.config.from_object(Config)
    
    # Register blueprints
    app.register_blueprint(auth_bp)
    app.register_blueprint(teacher_bp)
    app.register_blueprint(student_bp)
    
    @app.route('/')
    def home():
        return render_template('home.html')

    @app.route('/about')
    def about():
        return render_template('about.html')

    @app.route('/support')
    def support():
        return render_template('support.html')

    @app.route('/settings')
    def settings():
        return render_template('settings.html')

    @app.route('/toggle-theme')
    def toggle_theme():
        current_theme = session.get('theme', 'light')
        new_theme = 'dark' if current_theme == 'light' else 'light'
        session['theme'] = new_theme
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return {'success': True, 'theme': new_theme}
        next_url = request.args.get('next')
        if next_url and next_url.startswith('/'):
            return redirect(next_url)
        return redirect(url_for('home'))
        
    return app

def open_browser():
    """Automatically open the browser once server is ready."""
    url = f"http://{Config.HOST}:{Config.PORT}"
    logger.info(f"Opening browser at {url}")
    webbrowser.open(url)

app = create_app()

if __name__ == '__main__':
    logger.info("Starting AI Powered Automated AnswerSheet Evaluation System...")
    
    # Open browser automatically if not in the inner reloader subprocess
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        threading.Timer(1.25, open_browser).start()
        
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
