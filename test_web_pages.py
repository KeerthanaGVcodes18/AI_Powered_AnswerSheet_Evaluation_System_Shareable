"""
Live Web Server HTTP Integration Test Script
Tests running Flask web app at http://127.0.0.1:5000
"""

import sys
import requests
from pathlib import Path

BASE_URL = "http://127.0.0.1:5000"

def test_web_application():
    print("\n=======================================================")
    print("      TESTING LIVE WEB APPLICATION AT 127.0.0.1:5000   ")
    print("=======================================================\n")

    session = requests.Session()
    results = []

    # 1. Test Home Page
    print("[1] Testing Home Page GET /")
    try:
        r = session.get(f"{BASE_URL}/")
        assert r.status_code == 200, f"Expected status 200, got {r.status_code}"
        assert "SmartGrade" in r.text or "AI AnswerSheet" in r.text, "Home page content missing"
        results.append(("Home Page (/)", "PASS", f"200 OK ({len(r.text)} bytes)"))
        print("    --> PASS: Home page loaded successfully.")
    except Exception as e:
        results.append(("Home Page (/)", "FAIL", str(e)))
        print(f"    --> FAIL: {e}")

    # 2. Test About Page
    print("[2] Testing About Page GET /about")
    try:
        r = session.get(f"{BASE_URL}/about")
        assert r.status_code == 200
        assert "About Us" in r.text
        results.append(("About Page (/about)", "PASS", "200 OK"))
        print("    --> PASS: About page loaded successfully.")
    except Exception as e:
        results.append(("About Page (/about)", "FAIL", str(e)))
        print(f"    --> FAIL: {e}")

    # 3. Test Support Page
    print("[3] Testing Support Page GET /support")
    try:
        r = session.get(f"{BASE_URL}/support")
        assert r.status_code == 200
        results.append(("Support Page (/support)", "PASS", "200 OK"))
        print("    --> PASS: Support page loaded successfully.")
    except Exception as e:
        results.append(("Support Page (/support)", "FAIL", str(e)))
        print(f"    --> FAIL: {e}")

    # 4. Test Settings Page
    print("[4] Testing Settings Page GET /settings")
    try:
        r = session.get(f"{BASE_URL}/settings")
        assert r.status_code == 200
        results.append(("Settings Page (/settings)", "PASS", "200 OK"))
        print("    --> PASS: Settings page loaded successfully.")
    except Exception as e:
        results.append(("Settings Page (/settings)", "FAIL", str(e)))
        print(f"    --> FAIL: {e}")

    # 5. Test Teacher Register Form
    print("[5] Testing Teacher Register GET & POST /auth/register")
    try:
        r_get = session.get(f"{BASE_URL}/auth/register")
        assert r_get.status_code == 200

        # Post registration form
        email = f"teacher_webtest_{requests.utils.quote('test')}@univ.edu"
        payload = {
            "name": "Prof. Web Tester",
            "email": email,
            "password": "Password123!",
            "confirm_password": "Password123!"
        }
        r_post = session.post(f"{BASE_URL}/auth/register", data=payload, allow_redirects=True)
        assert r_post.status_code == 200
        results.append(("Teacher Register (/auth/register)", "PASS", "User registered successfully"))
        print("    --> PASS: Registration form functional.")
    except Exception as e:
        results.append(("Teacher Register (/auth/register)", "FAIL", str(e)))
        print(f"    --> FAIL: {e}")

    # 6. Test Teacher Login
    print("[6] Testing Teacher Login POST /auth/login")
    try:
        payload = {
            "email": email,
            "password": "Password123!"
        }
        r_login = session.post(f"{BASE_URL}/auth/login", data=payload, allow_redirects=True)
        assert r_login.status_code == 200
        assert "Dashboard" in r_login.text or "Educator Workspace" in r_login.text or "Welcome" in r_login.text
        results.append(("Teacher Login (/auth/login)", "PASS", "Authenticated & redirected to dashboard"))
        print("    --> PASS: Teacher login successful.")
    except Exception as e:
        results.append(("Teacher Login (/auth/login)", "FAIL", str(e)))
        print(f"    --> FAIL: {e}")

    # 7. Test Teacher Dashboard
    print("[7] Testing Teacher Dashboard GET /teacher/dashboard")
    try:
        r_dash = session.get(f"{BASE_URL}/teacher/dashboard")
        assert r_dash.status_code == 200
        assert "Teacher Dashboard" in r_dash.text
        assert "Upload Panel" in r_dash.text or "Examination Papers" in r_dash.text
        results.append(("Teacher Dashboard (/teacher/dashboard)", "PASS", "Dashboard rendered cleanly"))
        print("    --> PASS: Dashboard loaded with upload controls.")
    except Exception as e:
        results.append(("Teacher Dashboard (/teacher/dashboard)", "FAIL", str(e)))
        print(f"    --> FAIL: {e}")

    # 7b. Security Test: Fresh Session / Student Access to /teacher/dashboard is Restricted
    print("[7b] Security Test: Unauthorized / Student Access to /teacher/dashboard")
    try:
        anon_session = requests.Session()
        r_anon = anon_session.get(f"{BASE_URL}/teacher/dashboard", allow_redirects=True)
        assert "Teacher Dashboard" not in r_anon.text, "Teacher portal accessible without teacher authentication!"
        assert "Please log in" in r_anon.text or "Access Restricted" in r_anon.text, "Security warning missing"
        results.append(("Student Teacher Portal Block (/teacher/*)", "PASS", "Student / Anonymous access strictly blocked"))
        print("    --> PASS: Teacher Portal is protected; non-teachers cannot view it.")
    except Exception as e:
        results.append(("Student Teacher Portal Block (/teacher/*)", "FAIL", str(e)))
        print(f"    --> FAIL: {e}")

    # 8. Test Student Portal Lookup
    print("[8] Testing Student Lookup GET /student/lookup")
    try:
        r_student = session.get(f"{BASE_URL}/student/lookup")
        assert r_student.status_code == 200
        assert "Student Evaluation Lookup" in r_student.text or "CAPTCHA" in r_student.text or "USN" in r_student.text
        assert "data:image/png;base64," in r_student.text, "CAPTCHA image missing"
        results.append(("Student Portal (/student/lookup)", "PASS", "Loaded with CAPTCHA image"))
        print("    --> PASS: Student portal rendered with dynamic CAPTCHA image.")
    except Exception as e:
        results.append(("Student Portal (/student/lookup)", "FAIL", str(e)))
        print(f"    --> FAIL: {e}")

    # 8b. Test Student Result Verification GET /student/verify
    print("[8b] Testing Student Result Verification GET /student/verify")
    try:
        r_verify = session.get(f"{BASE_URL}/student/verify")
        assert r_verify.status_code == 200
        assert "Student Evaluation Lookup" in r_verify.text or "CAPTCHA" in r_verify.text or "USN" in r_verify.text
        results.append(("Result Verification (/student/verify)", "PASS", "Loaded verification page cleanly"))
        print("    --> PASS: Student Result Verification page loaded successfully.")
    except Exception as e:
        results.append(("Result Verification (/student/verify)", "FAIL", str(e)))
        print(f"    --> FAIL: {e}")

    # 8c. Test Student Read-Only Results GET /student/results
    print("[8c] Testing Student Read-Only Results GET /student/results")
    try:
        r_view = session.get(f"{BASE_URL}/student/results")
        assert r_view.status_code == 200
        assert "Published Evaluation Results" in r_view.text or "Read-Only Student Portal" in r_view.text
        results.append(("Student View Results (/student/results)", "PASS", "Loaded read-only results portal cleanly"))
        print("    --> PASS: Student read-only results page loaded successfully.")
    except Exception as e:
        results.append(("Student View Results (/student/results)", "FAIL", str(e)))
        print(f"    --> FAIL: {e}")

    # 9. Test Theme Toggle
    print("[9] Testing Theme Toggle GET /toggle-theme")
    try:
        r_theme = session.get(f"{BASE_URL}/toggle-theme", allow_redirects=True)
        assert r_theme.status_code == 200
        results.append(("Theme Toggle (/toggle-theme)", "PASS", "Theme toggled without errors"))
        print("    --> PASS: Theme toggle working.")
    except Exception as e:
        results.append(("Theme Toggle (/toggle-theme)", "FAIL", str(e)))
        print(f"    --> FAIL: {e}")

    print("\n-------------------------------------------------------")
    print("              LIVE WEB TEST SUMMARY REPORT             ")
    print("-------------------------------------------------------")
    passed = sum(1 for _, status, _ in results if status == "PASS")
    total = len(results)
    for endpoint, status, msg in results:
        print(f" {status:<4} | {endpoint:<40} | {msg}")
    print("-------------------------------------------------------")
    print(f" TOTAL PASSED: {passed}/{total} ({passed/total*100:.1f}%)")
    print("-------------------------------------------------------\n")

    return passed == total

if __name__ == '__main__':
    success = test_web_application()
    sys.exit(0 if success else 1)
