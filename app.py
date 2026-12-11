"""
Loan Default Risk Assessment – Flask application.

Loads the trained scikit-learn/XGBoost pipeline (home_credit_xgb_pipeline.joblib)
and exposes:
  GET  /           -> web interface
  POST /api/predict -> JSON risk assessment
  GET  /health      -> health check (used by Render)
"""
import os
import logging

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("loan-risk")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get(
    "MODEL_PATH", os.path.join(BASE_DIR, "model", "home_credit_xgb_pipeline.joblib")
)

# Risk-band cut-offs (probability of default). The model is trained with
# class weighting, so probabilities are shifted upward; tune these to your policy.
LOW_MAX = float(os.environ.get("RISK_LOW_MAX", 0.30))
MEDIUM_MAX = float(os.environ.get("RISK_MEDIUM_MAX", 0.55))

app = Flask(__name__)

# ----------------------------------------------------------------- model load
MODEL = None
MODEL_ERROR = None
INPUT_COLUMNS, CATEGORICAL_COLUMNS = [], []

try:
    MODEL = joblib.load(MODEL_PATH)
    pre = MODEL.named_steps["preprocessor"]
    INPUT_COLUMNS = list(pre.feature_names_in_)
    for name, _, cols in pre.transformers_:
        if name == "cat":
            CATEGORICAL_COLUMNS = list(cols)
    log.info("Model loaded: %d input columns", len(INPUT_COLUMNS))
except Exception as exc:  # keep the site up so /health explains the problem
    MODEL_ERROR = f"{type(exc).__name__}: {exc}"
    log.error("Could not load model from %s -> %s", MODEL_PATH, MODEL_ERROR)

# ------------------------------------------------------------ form definition
OPTIONS = {
    "contract_type": ["Cash loans", "Revolving loans"],
    "income_type": ["Working", "Commercial associate", "State servant", "Pensioner",
                    "Businessman", "Student", "Unemployed", "Maternity leave"],
    "education": ["Secondary / secondary special", "Higher education",
                  "Incomplete higher", "Lower secondary", "Academic degree"],
    "family_status": ["Married", "Single / not married", "Civil marriage",
                      "Separated", "Widow"],
    "housing": ["House / apartment", "With parents", "Municipal apartment",
                "Rented apartment", "Office apartment", "Co-op apartment"],
}


class ValidationError(ValueError):
    pass


def num(data, key, label, lo, hi, required=True):
    raw = data.get(key)
    if raw in (None, ""):
        if required:
            raise ValidationError(f"{label} is required.")
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise ValidationError(f"{label} must be a number.")
    if not (lo <= val <= hi):
        raise ValidationError(f"{label} must be between {lo:,.0f} and {hi:,.0f}.")
    return val


def choice(data, key, label):
    val = data.get(key)
    if val not in OPTIONS[key if key in OPTIONS else label]:
        raise ValidationError(f"Please select a valid {label}.")
    return val


def build_row(data):
    """Turn the form fields into the full feature row the pipeline expects."""
    income = num(data, "income", "Annual income", 1, 1e9)
    credit = num(data, "credit", "Loan amount", 1, 1e9)
    annuity = num(data, "annuity", "Annual repayment (annuity)", 1, 1e9)
    goods = num(data, "goods", "Goods price", 1, 1e9, required=False) or credit
    age = num(data, "age", "Age", 18, 80)
    years_emp = num(data, "years_employed", "Years employed", 0, 60)
    children = num(data, "children", "Number of children", 0, 15)
    ext = [num(data, f"ext{i}", f"External score {i}", 0, 1, required=False) for i in (1, 2, 3)]

    contract = choice(data, "contract_type", "contract type")
    income_type = choice(data, "income_type", "income type")
    education = choice(data, "education", "education")
    family = choice(data, "family_status", "family status")
    housing = choice(data, "housing", "housing")
    own_car = "Y" if data.get("own_car") == "Y" else "N"
    own_realty = "Y" if data.get("own_realty") == "Y" else "N"

    # In the training data pensioners / unemployed carry the placeholder 365243
    no_job = income_type in ("Pensioner", "Unemployed")
    days_employed = 365243 if no_job else -years_emp * 365

    values = {
        "NAME_CONTRACT_TYPE": contract,
        "NAME_INCOME_TYPE": income_type,
        "NAME_EDUCATION_TYPE": education,
        "NAME_FAMILY_STATUS": family,
        "NAME_HOUSING_TYPE": housing,
        "FLAG_OWN_CAR": own_car,
        "FLAG_OWN_REALTY": own_realty,
        "CNT_CHILDREN": children,
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": goods,
        "DAYS_BIRTH": -age * 365,
        "DAYS_EMPLOYED": days_employed,
        "EXT_SOURCE_1": ext[0],
        "EXT_SOURCE_2": ext[1],
        "EXT_SOURCE_3": ext[2],
        # same formulas as engineer_features() in the notebook
        "CREDIT_ANNUITY_RATIO": credit / annuity,
        "CREDIT_GOODS_RATIO": credit / goods,
        "BUREAU_DEBT_CREDIT_RATIO": 0.0,  # no bureau record -> 0, as in training
    }

    row = {}
    for col in INPUT_COLUMNS:
        v = values.get(col, np.nan)
        row[col] = np.nan if v is None else v
    df = pd.DataFrame([row], columns=INPUT_COLUMNS)
    for col in CATEGORICAL_COLUMNS:  # categorical imputer needs object dtype
        df[col] = df[col].astype(object)
    for col in INPUT_COLUMNS:
        if col not in CATEGORICAL_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    metrics = {
        "credit_to_income": credit / income,
        "annuity_to_income": annuity / income,
        "loan_to_value": credit / goods,
        "implied_term_years": credit / annuity,
    }
    return df, metrics


def band(p):
    if p < LOW_MAX:
        return "Low", "Approve – standard terms"
    if p < MEDIUM_MAX:
        return "Medium", "Manual review recommended"
    return "High", "Decline or request additional security"


# --------------------------------------------------------------------- routes
@app.route("/")
def index():
    return render_template("index.html", options=OPTIONS, model_ready=MODEL is not None)


@app.route("/health")
def health():
    if MODEL is None:
        return jsonify(status="degraded", model_loaded=False, error=MODEL_ERROR), 503
    return jsonify(status="ok", model_loaded=True, input_columns=len(INPUT_COLUMNS))


@app.route("/api/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return jsonify(error="Model is not available on the server."), 503
    data = request.get_json(silent=True) or request.form.to_dict()
    try:
        df, metrics = build_row(data)
        prob = float(MODEL.predict_proba(df)[0, 1])
    except ValidationError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        log.exception("Prediction failed")
        return jsonify(error="Prediction failed. Please check the inputs and try again."), 500

    level, action = band(prob)
    return jsonify(
        probability_default=round(prob, 4),
        score=int(round((1 - prob) * 100)),
        risk_level=level,
        recommendation=action,
        metrics={k: round(v, 3) for k, v in metrics.items()},
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
