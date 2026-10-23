# Project Rules & Architectural Guidelines

## Tech Stack & Core Constraints
* **Backend:** Python + Flask
* **Database:** SQLite
* **Frontend:** HTML + CSS + Jinja2 templates
* **NO JavaScript:** Pure server-side rendering with HTML/CSS only.
* **NO External AI APIs:** No API keys, no external cloud dependencies.
* **NO Gemini / NO OpenAI / NO Ollama:** All logic, NLP, or evaluation algorithms must run locally via Python libraries without external generative AI APIs.

## Development & Engineering Principles
* **Modular Python Architecture:** Keep components cleanly separated (e.g., blueprints/routes, models, evaluation engine, utilities).
* **Minimal Changes:** Avoid unnecessary refactoring and keep changes focused on the active task.
* **Preserve Working Code:** Do not rewrite working code unnecessarily.
* **Step-by-Step / Phased Delivery:** Build one phase at a time.
* **Comprehensive Testing:** Test every phase thoroughly before moving to the next.
