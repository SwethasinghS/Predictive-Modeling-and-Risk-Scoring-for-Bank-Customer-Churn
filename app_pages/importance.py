import pandas as pd
import streamlit as st

from churn.app_utils import PRETTY, ROOT, load_bundle

meta = load_bundle()["meta"]

st.title("Feature importance")
st.caption("Which factors drive churn predictions, measured three ways. SHAP and permutation importance are the "
           "most reliable; model-native importance is shown for comparison across models.")

source = st.segmented_control(
    "Method", ["SHAP", "Permutation", "Model-native"], default="SHAP", required=True,
    help="SHAP: mean absolute contribution per feature (best model). Permutation: drop in test ROC-AUC when a "
         "raw business field is shuffled. Model-native: coefficients or impurity importance.")

if source == "SHAP":
    imp = meta["shap_importance"]; unit = "Mean |SHAP| (log-odds)"
elif source == "Permutation":
    imp = meta["permutation_importance"]; unit = "Drop in ROC-AUC"
else:
    m = st.selectbox("Model", list(meta["native_importance"]), index=list(meta["native_importance"]).index(meta["best_model"]))
    imp = meta["native_importance"][m]
    unit = "|Coefficient|" if m == "Logistic Regression" else "Impurity importance"

df = pd.DataFrame({"Feature": [PRETTY.get(k, k) for k in imp], "Importance": list(imp.values())})
df = df.head(15).iloc[::-1]
GROUP = {
    "Age": "Demographic", "Gender_Female": "Demographic", "Gender_Male": "Demographic", "Gender": "Demographic",
    "Geography_France": "Demographic", "Geography_Germany": "Demographic", "Geography_Spain": "Demographic",
    "Geography": "Demographic",
    "IsActiveMember": "Engagement", "EngagementProduct": "Engagement",
    "NumOfProducts": "Products", "ProductDensity": "Products", "HasCrCard": "Products",
    "Balance": "Financial", "EstimatedSalary": "Financial", "CreditScore": "Financial",
    "BalanceSalaryRatio": "Financial", "ZeroBalance": "Financial",
    "Tenure": "Relationship", "AgeTenure": "Relationship", "TenureAgeRatio": "Relationship",
}


with st.container(border=True):
    st.subheader(f"Top drivers by {source} importance" if source != "Model-native" else "Top drivers by model-native importance")
    st.echarts_chart({
        "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"}, "dataset": {"source": df}, "grid": {"left": 170},
        "xAxis": {"type": "value", "name": unit, "nameLocation": "middle", "nameGap": 28},
        "yAxis": {"type": "category"},
        "series": [{"type": "bar", "encode": {"x": "Importance", "y": "Feature"},
                    "label": {"show": True, "position": "right", "formatter": "{@Importance}"}}],
    }, height=60 + 24 * len(df), alt=f"Top churn drivers by {source} importance, led by "
                                     f"{df['Feature'].iloc[-1]} and {df['Feature'].iloc[-2]}")

with st.container(border=True):
    st.subheader("Behavioural versus demographic signal")
    g = pd.DataFrame({"Feature": list(meta["shap_importance"]),
                      "Importance": list(meta["shap_importance"].values())})
    g["Group"] = g["Feature"].map(GROUP).fillna("Other")
    agg = g.groupby("Group", as_index=False)["Importance"].sum().sort_values("Importance")
    agg["Share"] = agg["Importance"] / agg["Importance"].sum()
    st.echarts_chart({
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"}, "dataset": {"source": agg[["Group", "Share"]]},
        "grid": {"left": 110}, "xAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
        "yAxis": {"type": "category"},
        "series": [{"type": "bar", "encode": {"x": "Share", "y": "Group"},
                    "label": {"show": True, "position": "right", "formatter": "percent"}}],
    }, height=230, alt="Share of total SHAP importance by feature group: demographics 40%, products and "
                       "engagement together 37%, tenure lowest")
    st.caption("Share of total mean |SHAP| by feature group (interaction features assigned to the group they mainly describe).")

with st.container(border=True):
    st.subheader("Partial dependence")
    st.caption("Average predicted churn probability as one feature varies, all else held at observed values.")
    feats = list(meta["pdp"])
    sel = st.pills("Features", feats, default=["Age", "NumOfProducts", "IsActiveMember"], selection_mode="multi",
                   format_func=lambda f: PRETTY.get(f, f))
    cols = st.columns(3)
    for i, f in enumerate(sel):
        d = pd.DataFrame({f: meta["pdp"][f]["x"], "Churn probability": meta["pdp"][f]["y"]})
        cols[i % 3].echarts_chart({
            "title": {"text": PRETTY.get(f, f), "textStyle": {"fontSize": 13}},
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"}, "dataset": {"source": d},
            "xAxis": {"type": "value", "scale": True}, "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
            "series": [{"type": "line", "showSymbol": False, "encode": {"x": f, "y": "Churn probability"}}],
        }, height=240, alt=f"Partial dependence of churn probability on {PRETTY.get(f, f)}")

with st.expander("SHAP summary plot (beeswarm)", icon=":material/scatter_plot:"):
    st.image(str(ROOT / "reports" / "figures" / "shap_summary.png"),
             alt="SHAP beeswarm: older age, 3–4 products, inactivity, Germany and female gender raise churn risk")
