import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from churn.app_utils import load_bundle, load_test_scores, portfolio_scores, threshold

meta = load_bundle()["meta"]
thr = threshold()
scores = load_test_scores()

st.title("Probability distribution")
st.caption(f"How predicted churn probabilities spread across the held-out test set ({len(scores):,} customers "
           "the models never saw), and what the current threshold means for precision and recall.")

models = [c for c in scores.columns if c != "y_true"]
model = st.segmented_control("Model", models, default=meta["best_model"], required=True)
y, p = scores["y_true"].to_numpy(), scores[model].to_numpy()
yhat = (p >= thr).astype(int)

with st.container(horizontal=True):
    st.metric("ROC-AUC", f"{roc_auc_score(y, p):.3f}", border=True)
    st.metric("Accuracy", f"{accuracy_score(y, yhat):.1%}", border=True)
    st.metric("Precision", f"{precision_score(y, yhat, zero_division=0):.1%}", border=True,
              help="Of the customers flagged, the share who really churned.")
    st.metric("Recall", f"{recall_score(y, yhat):.1%}", border=True,
              help="Of the customers who churned, the share the model flagged.")
    st.metric("F1-score", f"{f1_score(y, yhat):.3f}", border=True)

bins = np.linspace(0, 1, 21)
labels = [f"{bins[i]:.2f}" for i in range(20)]
idx = np.clip(np.digitize(p, bins) - 1, 0, 19)
hist = pd.DataFrame({"Probability": labels,
                     "Retained": np.bincount(idx[y == 0], minlength=20),
                     "Churned": np.bincount(idx[y == 1], minlength=20)})
thr_label = labels[min(int(thr * 20), 19)]

left, right = st.columns([1.4, 1])
with left, st.container(border=True):
    st.subheader("Predicted probability by actual outcome")
    st.echarts_chart({
        "legend": {}, "tooltip": {"trigger": "axis"},
        "dataset": {"source": hist},
        "grid": {"bottom": 50}, "xAxis": {"type": "category", "name": "Predicted churn probability (bin start)",
                                          "nameLocation": "middle", "nameGap": 30},
        "yAxis": {"type": "value"},
        "series": [
            {"type": "bar", "name": "Retained", "stack": "s", "encode": {"x": "Probability", "y": "Retained"},
             "itemStyle": {"color": "#2563eb"}},
            {"type": "bar", "name": "Churned", "stack": "s", "encode": {"x": "Probability", "y": "Churned"},
             "itemStyle": {"color": "#dc2626"},
             "markLine": {"symbol": "none", "data": [{"xAxis": thr_label, "name": f"Threshold {thr:.2f}"}],
                          "label": {"formatter": f"Threshold {thr:.2f}"}}},
        ],
    }, height=360, alt="Retained customers cluster at low predicted probabilities; churners spread toward high "
                       "probabilities")

with right, st.container(border=True):
    st.subheader("Confusion matrix")
    tn = int(((yhat == 0) & (y == 0)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum()); tp = int(((yhat == 1) & (y == 1)).sum())
    st.table(pd.DataFrame({"Pred. stay": [tn, fn], "Pred. churn": [fp, tp]},
                          index=["Stayed", "Churned"]),
             alt=f"{tp} churners caught, {fn} missed, {fp} false alarms")
    st.markdown(f"- **{tp}** churners caught, **{fn}** missed\n- **{fp}** false alarms among "
                f"{tn + fp:,} loyal customers")

with st.container(border=True):
    st.subheader("Model comparison (test set)")
    rows = []
    for m in models:
        r = meta["results"][m]
        q = scores[m].to_numpy(); qh = (q >= thr).astype(int)
        rows.append({"Model": m, "CV ROC-AUC": r["cv"]["roc_auc"], "Test ROC-AUC": roc_auc_score(y, q),
                     "Accuracy": accuracy_score(y, qh), "Precision": precision_score(y, qh, zero_division=0),
                     "Recall": recall_score(y, qh), "F1": f1_score(y, qh)})
    pct = st.column_config.NumberColumn(format="percent")
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 column_config={"CV ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
                                "Test ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
                                "F1": st.column_config.NumberColumn(format="%.3f"),
                                "Accuracy": pct, "Precision": pct, "Recall": pct},
                 alt="Boosted tree models lead on ROC-AUC; logistic regression trails")
    st.caption(f"Classification metrics use the current threshold ({thr:.2f}).")

with st.container(border=True):
    st.subheader("Portfolio risk profile")
    port = portfolio_scores()
    port["Risk band"] = pd.cut(port["ChurnProbability"], [-0.01, 0.3, 0.6, 1.0], labels=["Low", "Medium", "High"])
    by = st.segmented_control("Break down by", ["Geography", "Gender", "NumOfProducts", "IsActiveMember"],
                              default="Geography", required=True,
                              format_func=lambda c: {"NumOfProducts": "Products held",
                                                     "IsActiveMember": "Active member"}.get(c, c))
    tab = (port.assign(**{by: port[by].astype(str)})
           .pivot_table(index=by, columns="Risk band", values="ChurnProbability", aggfunc="size", observed=False)
           .reset_index())
    tab.columns = [str(c) for c in tab.columns]
    st.echarts_chart({
        "legend": {}, "tooltip": {"trigger": "axis"}, "dataset": {"source": tab},
        "xAxis": {"type": "category"}, "yAxis": {"type": "value", "name": "Customers"},
        "series": [{"type": "bar", "stack": "r", "name": b, "encode": {"x": by, "y": b},
                    "itemStyle": {"color": c}}
                   for b, c in (("Low", "#16a34a"), ("Medium", "#f59e0b"), ("High", "#dc2626"))],
    }, height=320, alt=f"Number of customers in each churn risk band by {by}")
    st.caption(f"All {len(port):,} customers scored with {meta['best_model']}. High ≥ 60%, medium 30–60%.")
