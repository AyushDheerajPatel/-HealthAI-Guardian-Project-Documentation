# HealthAI Guardian

Short app for Alzheimer / cognitive screening: FastAPI backend + React frontend.

Quick start (Windows PowerShell)

Backend:
```powershell
cd alz-backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt  # or: pip install fastapi uvicorn joblib numpy google-generativeai pydantic
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Frontend:
```powershell
cd cognitive-ui
npm install
npm start
```

Notes
- Backend loads model artifacts from `alz-backend/` (pickles). Only run with trusted artifacts.
- This project is for development/demo use; secure CORS, auth, and HTTPS before production.
