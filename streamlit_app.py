"""Customer churn analytics – Streamlit entry point.

Run:  streamlit run streamlit_app.py
"""
import streamlit as st

from churn.app_utils import load_bundle

st.set_page_config(page_title="Bank churn analytics", page_icon=":material/account_balance:", layout="wide")

bundle = load_bundle()
meta = bundle["meta"]

pages = {
    "Predict": [
        st.Page("app_pages/calculator.py", title="Churn risk calculator", icon=":material/calculate:", default=True),
        st.Page("app_pages/whatif.py", title="What-if simulator", icon=":material/tune:"),
    ],
    "Analyse": [
        st.Page("app_pages/distribution.py", title="Probability distribution", icon=":material/bar_chart:"),
        st.Page("app_pages/importance.py", title="Feature importance", icon=":material/insights:"),
        st.Page("app_pages/insights.py", title="Customer insights", icon=":material/groups:"),
    ],
}
page = st.navigation(pages)

with st.sidebar:
    st.caption("Settings shared by every page")
    st.slider(
        "Churn flag threshold", 0.05, 0.95, round(meta["threshold"], 2), 0.01, key="threshold",
        help=f"Default {meta['threshold']:.2f} maximises F1 on cross-validated training predictions. "
             "Lower it to catch more churners (higher recall), raise it to cut false alarms (higher precision).",
    )
    best = meta["results"][meta["best_model"]]
    st.caption(f"Model: **{meta['best_model']}** · test ROC-AUC {best['test@0.5']['roc_auc']:.3f} · "
               f"trained on {meta['train_size']:,} customers")

page.run()
