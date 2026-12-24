import streamlit as st

from churn.app_utils import (DEFAULT_CUSTOMER, band_label, contribution_chart, customer_inputs, explain,
                             gauge, load_bundle, predict, recommendations, threshold)

bundle = load_bundle()
meta = bundle["meta"]
thr = threshold()

st.title("Churn risk calculator")
st.caption("Enter a customer's details to get their churn probability, risk flag, the drivers behind the "
           "score and suggested retention actions.")

model_names = list(bundle["models"])
model_name = st.selectbox("Model", model_names, index=model_names.index(meta["best_model"]),
                          format_func=lambda m: f"{m} (recommended)" if m == meta["best_model"] else m)

with st.form("calc_form", border=True):
    rec = customer_inputs(st.session_state.get("customer", DEFAULT_CUSTOMER), key="calc")
    submitted = st.form_submit_button("Score customer", icon=":material/calculate:", type="primary")

if submitted:
    st.session_state["customer"] = rec
rec = st.session_state.get("customer", DEFAULT_CUSTOMER)

p = predict(rec, model_name)
flag = p >= thr
band = band_label(p)

with st.container(border=True):
    st.subheader("Prediction")
    g, info = st.columns([1, 1.2], vertical_alignment="center")
    with g:
        st.echarts_chart(gauge(p, thr), height=250, alt=f"Churn probability {p:.0%}, {band.lower()} risk")
    with info:
        with st.container(horizontal=True):
            st.metric("Churn probability", f"{p:.1%}", border=True)
            st.metric("Risk band", band, border=True)
            st.metric("Churn flag", "Will churn" if flag else "Likely to stay", border=True,
                      help=f"Flagged when probability is at least {thr:.0%}.")
        if flag:
            st.error(f"Flagged as a likely churner ({p:.1%} ≥ {thr:.0%} threshold).", icon=":material/warning:")
        else:
            st.success(f"Below the churn threshold ({p:.1%} < {thr:.0%}).", icon=":material/check_circle:")
        others = {m: predict(rec, m) for m in model_names}
        st.caption("All models: " + " · ".join(f"{m} {v:.0%}" for m, v in others.items()))

with st.container(border=True):
    st.subheader("Why this score")
    contrib = explain(rec)
    opt, h = contribution_chart(contrib)
    st.echarts_chart(opt, height=h, alt="Factors pushing this customer's churn risk up or down: top "
                     + ", ".join(contrib["feature"].head(3)))
    st.caption(f"SHAP contributions from the {meta['best_model']} model, in log-odds. Red bars raise the "
               "churn risk, blue bars lower it.")

with st.container(border=True):
    st.subheader("Suggested retention actions")
    for tip in recommendations(rec):
        st.markdown(f"- {tip}")

st.page_link("app_pages/whatif.py", label="Test changes to this customer in the what-if simulator",
             icon=":material/arrow_forward:")
