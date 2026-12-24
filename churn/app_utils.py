"""Cached loaders, prediction helpers and shared widgets for the Streamlit app."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

from churn.features import RAW_FEATURES, TARGET, add_features, feature_names, load_raw, risk_band

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "European_Bank.csv"

DEFAULT_CUSTOMER = {
    "CreditScore": 650.0, "Geography": "France", "Gender": "Female", "Age": 45.0, "Tenure": 4.0,
    "Balance": 95000.0, "NumOfProducts": 1.0, "HasCrCard": 1.0, "IsActiveMember": 0.0,
    "EstimatedSalary": 100000.0,
}

PRETTY = {
    "CreditScore": "Credit score", "Age": "Age", "Tenure": "Tenure", "Balance": "Balance",
    "NumOfProducts": "Products held", "HasCrCard": "Has credit card", "IsActiveMember": "Active member",
    "EstimatedSalary": "Estimated salary", "BalanceSalaryRatio": "Balance / salary ratio",
    "ProductDensity": "Product density", "EngagementProduct": "Engagement x products",
    "AgeTenure": "Age x tenure", "TenureAgeRatio": "Tenure / age ratio", "ZeroBalance": "Zero balance",
    "Geography_France": "Geography: France", "Geography_Germany": "Geography: Germany",
    "Geography_Spain": "Geography: Spain", "Gender_Female": "Gender: female", "Gender_Male": "Gender: male",
    "Geography": "Geography", "Gender": "Gender",
}


@st.cache_resource
def load_bundle() -> dict:
    if not (MODELS_DIR / "models.joblib").exists():
        st.error("Model files not found. Run `python train.py` first.", icon=":material/error:")
        st.stop()
    bundle = joblib.load(MODELS_DIR / "models.joblib")
    bundle["meta"] = json.loads((MODELS_DIR / "metadata.json").read_text())
    return bundle


@st.cache_data
def load_test_scores() -> pd.DataFrame:
    return pd.read_csv(MODELS_DIR / "test_scores.csv")


@st.cache_data
def load_data() -> pd.DataFrame:
    return load_raw(str(DATA_PATH))


@st.cache_data
def portfolio_scores() -> pd.DataFrame:
    """Score every customer in the file with the best model."""
    b = load_bundle()
    df = load_data()
    df = df.assign(ChurnProbability=b["models"][b["best"]].predict_proba(to_frame(df))[:, 1])
    return df


@st.cache_resource
def shap_explainer():
    b = load_bundle()
    pipe = b["models"][b["best"]]
    return shap.TreeExplainer(pipe.named_steps["model"])


def to_frame(rec) -> pd.DataFrame:
    df = pd.DataFrame([rec]) if isinstance(rec, dict) else rec
    df = df[RAW_FEATURES].copy()
    num = [c for c in RAW_FEATURES if c not in ("Geography", "Gender")]
    df[num] = df[num].astype(float)
    return df


def predict(rec: dict, model_name: str | None = None) -> float:
    b = load_bundle()
    return float(b["models"][model_name or b["best"]].predict_proba(to_frame(rec))[:, 1][0])


def predict_many(recs: list[dict]) -> list[float]:
    b = load_bundle()
    return b["models"][b["best"]].predict_proba(to_frame(pd.DataFrame(recs)))[:, 1].tolist()


def explain(rec: dict) -> pd.DataFrame:
    """SHAP contributions (log-odds) of the best model for one customer."""
    b = load_bundle()
    prep = b["models"][b["best"]].named_steps["prep"]
    xt = prep.transform(to_frame(rec))
    sv = shap_explainer().shap_values(xt)
    sv = sv[1] if isinstance(sv, list) else sv
    sv = sv[..., 1] if sv.ndim == 3 else sv
    raw = add_features(to_frame(rec)).iloc[0]
    out = pd.DataFrame({"feature": [f"{PRETTY.get(f, f)} = {_show(f, raw, xt[0][i])}"
                                    for i, f in enumerate(feature_names(prep))], "shap": sv[0]})
    return out.reindex(out["shap"].abs().sort_values(ascending=False).index)


def _show(f: str, raw: pd.Series, enc: float) -> str:
    if f.startswith(("Geography_", "Gender_")):
        return "yes" if enc > 0.5 else "no"
    v = raw[f]
    if f in ("HasCrCard", "IsActiveMember", "ZeroBalance"):
        return "yes" if v else "no"
    if f in ("Balance", "EstimatedSalary"):
        return f"€{v:,.0f}"
    if f in ("BalanceSalaryRatio", "ProductDensity", "TenureAgeRatio"):
        return f"{v:.2f}"
    return f"{v:,.0f}"


def threshold() -> float:
    return float(st.session_state.get("threshold", load_bundle()["meta"]["threshold"]))


def customer_inputs(defaults: dict, key: str) -> dict:
    """Render the full customer form body; returns the record."""
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Profile**")
        geo = st.selectbox("Geography", ["France", "Germany", "Spain"],
                           index=["France", "Germany", "Spain"].index(defaults["Geography"]), key=f"{key}_geo")
        gender = st.segmented_control("Gender", ["Female", "Male"], default=defaults["Gender"],
                                      key=f"{key}_gender", required=True)
        age = st.number_input("Age", 18, 92, int(defaults["Age"]), key=f"{key}_age")
        salary = st.number_input("Estimated salary (€)", 0, 250_000, int(defaults["EstimatedSalary"]),
                                 step=1000, key=f"{key}_salary")
    with c2:
        st.markdown("**Relationship**")
        tenure = st.slider("Tenure (years)", 0, 10, int(defaults["Tenure"]), key=f"{key}_tenure")
        credit = st.slider("Credit score", 350, 850, int(defaults["CreditScore"]), key=f"{key}_credit")
        balance = st.number_input("Account balance (€)", 0, 260_000, int(defaults["Balance"]), step=1000,
                                  key=f"{key}_balance")
    with c3:
        st.markdown("**Engagement and products**")
        products = st.segmented_control("Products held", [1, 2, 3, 4], default=int(defaults["NumOfProducts"]),
                                        key=f"{key}_products", required=True)
        active = st.toggle("Active member", bool(defaults["IsActiveMember"]), key=f"{key}_active")
        card = st.toggle("Has credit card", bool(defaults["HasCrCard"]), key=f"{key}_card")
    return {"CreditScore": float(credit), "Geography": geo, "Gender": gender, "Age": float(age),
            "Tenure": float(tenure), "Balance": float(balance), "NumOfProducts": float(products),
            "HasCrCard": float(card), "IsActiveMember": float(active), "EstimatedSalary": float(salary)}


def recommendations(rec: dict) -> list[str]:
    tips = []
    if not rec["IsActiveMember"]:
        tips.append("**Re-engage**: inactive members churn roughly twice as often. Trigger a relationship-manager "
                    "call, digital-banking onboarding or a usage incentive.")
    if rec["NumOfProducts"] == 1:
        tips.append("**Deepen the relationship**: single-product customers churn ~28% vs ~8% for two products. "
                    "Offer a relevant second product (savings, card, insurance).")
    if rec["NumOfProducts"] >= 3:
        tips.append("**Review product fit**: customers with 3–4 products churn at 83–100%, which points to "
                    "mis-sold or burdensome bundles. Run a needs review and simplify.")
    if 45 <= rec["Age"] <= 65:
        tips.append("**Life-stage offer**: customers aged 45–65 are the highest-risk age group. Offer "
                    "retirement planning or wealth advisory.")
    if rec["Geography"] == "Germany":
        tips.append("**Regional focus**: German customers churn at about twice the rate of French or Spanish "
                    "customers. Check local pricing and competitor offers.")
    if rec["Balance"] > 0 and rec["NumOfProducts"] == 1 and not rec["IsActiveMember"]:
        tips.append("**Protect deposits**: a funded but passive single-product account is a classic "
                    "pre-attrition pattern. Prioritise for outreach.")
    return tips or ["No major risk drivers. Maintain standard service and loyalty communications."]


def band_label(p: float) -> str:
    return risk_band(p)


def fmt_pct(x: float) -> str:
    return f"{x:.1%}"


def gauge(p: float, thr: float) -> dict:
    return {
        "series": [{
            "type": "gauge", "min": 0, "max": 100, "splitNumber": 5, "radius": "90%", "center": ["50%", "55%"],
            "axisLine": {"lineStyle": {"width": 14, "color": [[0.3, "#16a34a"], [0.6, "#f59e0b"], [1, "#dc2626"]]}},
            "pointer": {"show": True, "length": "60%"},
            "axisTick": {"show": False}, "splitLine": {"length": 8},
            "axisLabel": {"distance": 20, "fontSize": 10},
            "detail": {"valueAnimation": True, "formatter": "{value}%", "fontSize": 26, "offsetCenter": [0, "65%"]},
            "title": {"show": False},
            "data": [{"value": round(p * 100, 1), "name": f"Churn probability (flag at {thr:.0%})"}],
        }]
    }


def contribution_chart(contrib: pd.DataFrame, top: int = 10) -> tuple[dict, int]:
    d = contrib.head(top).iloc[::-1].copy()
    d["Raises risk"] = d["shap"].where(d["shap"] > 0)
    d["Lowers risk"] = d["shap"].where(d["shap"] <= 0)
    d = d[["feature", "Raises risk", "Lowers risk"]]
    option = {
        "legend": {}, "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
        "dataset": {"source": d}, "grid": {"left": 210, "right": 20, "bottom": 40},
        "xAxis": {"type": "value", "name": "Contribution (log-odds)", "nameLocation": "middle", "nameGap": 26}, "yAxis": {"type": "category"},
        "series": [
            {"type": "bar", "name": "Raises risk", "stack": "s", "encode": {"x": "Raises risk", "y": "feature"},
             "itemStyle": {"color": "#dc2626"}},
            {"type": "bar", "name": "Lowers risk", "stack": "s", "encode": {"x": "Lowers risk", "y": "feature"},
             "itemStyle": {"color": "#2563eb"}},
        ],
    }
    return option, 90 + 26 * len(d)

