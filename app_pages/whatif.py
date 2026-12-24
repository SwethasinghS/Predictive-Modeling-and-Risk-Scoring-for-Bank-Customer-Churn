import pandas as pd
import streamlit as st

from churn.app_utils import (DEFAULT_CUSTOMER, band_label, load_bundle, portfolio_scores, predict, predict_many,
                             threshold)
from churn.features import RAW_FEATURES

meta = load_bundle()["meta"]
thr = threshold()
st.session_state.setdefault("whatif_version", 0)

st.title("What-if scenario simulator")
st.caption("Start from a customer, change engagement and product levers, and watch the churn probability move. "
           "Demographics stay fixed: the levers are things the bank can influence.")


def load_random_high_risk():
    pool = portfolio_scores()
    pick = pool[pool["ChurnProbability"] >= 0.6].sample(1).iloc[0]
    st.session_state["customer"] = {c: (pick[c] if c in ("Geography", "Gender") else float(pick[c]))
                                    for c in RAW_FEATURES}
    st.session_state["whatif_version"] += 1


def reset_levers():
    st.session_state["whatif_version"] += 1


base = st.session_state.get("customer", DEFAULT_CUSTOMER)
v = st.session_state["whatif_version"]

with st.container(horizontal=True):
    st.button("Load a random high-risk customer", icon=":material/shuffle:", on_click=load_random_high_risk)
    st.button("Reset levers", icon=":material/restart_alt:", on_click=reset_levers)

with st.expander("Baseline customer", icon=":material/person:"):
    st.dataframe(pd.DataFrame([base]), hide_index=True, alt="Baseline customer attributes")
    st.caption("Change the baseline on the churn risk calculator page.")

levers, results = st.columns([1, 1.6])
with levers, st.container(border=True):
    st.subheader("Levers")
    active = st.toggle("Active member", bool(base["IsActiveMember"]), key=f"wi_active_{v}")
    products = st.segmented_control("Products held", [1, 2, 3, 4], default=int(base["NumOfProducts"]),
                                    key=f"wi_products_{v}", required=True)
    card = st.toggle("Has credit card", bool(base["HasCrCard"]), key=f"wi_card_{v}")
    balance = st.slider("Account balance (€)", 0, 260_000, int(base["Balance"]), 1000, key=f"wi_balance_{v}")
    tenure = st.slider("Tenure (years)", 0, 10, int(base["Tenure"]), key=f"wi_tenure_{v}")
    credit = st.slider("Credit score", 350, 850, int(base["CreditScore"]), key=f"wi_credit_{v}")

scenario = {**base, "IsActiveMember": float(active), "NumOfProducts": float(products), "HasCrCard": float(card),
            "Balance": float(balance), "Tenure": float(tenure), "CreditScore": float(credit)}
p0, p1 = predict(base), predict(scenario)

with results:
    with st.container(horizontal=True):
        st.metric("Baseline churn probability", f"{p0:.1%}", border=True,
                  help=f"{band_label(p0)} risk; {'flagged' if p0 >= thr else 'not flagged'}")
        delta = f"{(p1 - p0) * 100:+.1f} pts" if abs(p1 - p0) >= 0.0005 else None
        st.metric("Scenario churn probability", f"{p1:.1%}", delta=delta,
                  delta_color="inverse", border=True,
                  help=f"{band_label(p1)} risk; {'flagged' if p1 >= thr else 'not flagged'}")
        st.metric("Scenario risk band", band_label(p1), border=True)
    if p0 >= thr > p1:
        st.success("This scenario moves the customer below the churn flag threshold.", icon=":material/check_circle:")
    elif p1 >= thr:
        st.warning(f"Still above the {thr:.0%} churn flag threshold.", icon=":material/warning:")

st.subheader("Sensitivity analysis")
st.caption("How this scenario customer's churn probability responds as one lever changes, others held fixed. "
           "The dashed line is the churn flag threshold.")


def axis(name: str) -> dict:
    return {"type": "category", "name": name, "nameLocation": "middle", "nameGap": 28}


pct_axis = {"type": "value", "min": 0, "axisLabel": {"formatter": "percent"}}
thr_line = {"symbol": "none", "data": [{"yAxis": thr}], "label": {"show": False}}

grid = pd.DataFrame({"Products": ["1", "2", "3", "4"]})
for label, a in (("Active", 1.0), ("Inactive", 0.0)):
    grid[label] = predict_many([{**scenario, "NumOfProducts": float(n), "IsActiveMember": a} for n in range(1, 5)])
t = pd.DataFrame({"Tenure": [str(x) for x in range(11)],
                  "Churn probability": predict_many([{**scenario, "Tenure": float(x)} for x in range(11)])})
bal_grid = list(range(0, 260_001, 20_000))
b = pd.DataFrame({"Balance": [f"€{x // 1000}k" for x in bal_grid],
                  "Churn probability": predict_many([{**scenario, "Balance": float(x)} for x in bal_grid])})

c1, c2, c3 = st.columns(3)
with c1, st.container(border=True):
    st.markdown("**Products held and engagement**")
    st.echarts_chart({
        "legend": {"top": 0}, "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "grid": {"top": 40, "bottom": 45},
        "dataset": {"source": grid}, "xAxis": axis("Products held"), "yAxis": {**pct_axis, "max": 1},
        "series": [{"type": "bar", "name": "Active", "encode": {"x": "Products", "y": "Active"}},
                   {"type": "bar", "name": "Inactive", "encode": {"x": "Products", "y": "Inactive"},
                    "markLine": thr_line}],
    }, height=280, alt="Churn probability by products held for this customer, active versus inactive")
for col, df, x in ((c2, t, "Tenure"), (c3, b, "Balance")):
    with col, st.container(border=True):
        st.markdown(f"**{x}**")
        st.echarts_chart({
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"}, "grid": {"bottom": 45},
            "dataset": {"source": df}, "xAxis": axis("Years with the bank" if x == "Tenure" else "Account balance"),
            "yAxis": pct_axis,
            "series": [{"type": "line", "encode": {"x": x, "y": "Churn probability"}, "markLine": thr_line}],
        }, height=280, alt=f"Churn probability for this customer as {x.lower()} changes")
