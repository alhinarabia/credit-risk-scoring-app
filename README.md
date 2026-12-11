# Meridian Credit Intelligence – Loan Default Risk App

Flask web app that serves the XGBoost pipeline trained in
`home_credit_loan_default_documented.ipynb`.

## Project structure
```
app.py                  Flask app + prediction API
templates/index.html    Web interface
static/css/style.css    Styling
static/js/app.js        Front-end logic
model/                  <- put home_credit_xgb_pipeline.joblib here
requirements.txt        Python dependencies
render.yaml             Render blueprint
```

## 1. Prepare
1. Run the notebook on Kaggle, including the last (deployment) cell.
2. Download `home_credit_xgb_pipeline.joblib` and the generated `requirements.txt`.
3. Copy the `.joblib` into `model/` and overwrite `requirements.txt`.
4. In `render.yaml`, set `PYTHON_VERSION` to the version the notebook printed.

## 2. Run locally
```bash
pip install -r requirements.txt
python app.py        # http://localhost:5000
```

## 3. Deploy on Render
1. Push this folder to a GitHub repository (include the `.joblib`).
2. Render dashboard → **New → Blueprint** (or **Web Service**) → select the repo.
3. If using Web Service: Build `pip install -r requirements.txt`,
   Start `gunicorn app:app --workers 1 --threads 2 --timeout 120`.
4. After deploy, open `/health` – it should return `{"status":"ok"}`.

## Configuration
| Variable | Default | Meaning |
|---|---|---|
| `RISK_LOW_MAX` | 0.30 | Below this default probability → Low risk |
| `RISK_MEDIUM_MAX` | 0.55 | Below this → Medium, otherwise High |
| `MODEL_PATH` | model/home_credit_xgb_pipeline.joblib | Model location |

Free Render instances sleep after inactivity; the first request may take ~30–60 s.
