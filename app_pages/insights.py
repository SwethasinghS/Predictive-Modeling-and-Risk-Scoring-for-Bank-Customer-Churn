import pandas as pd
import streamlit as st

from churn.app_utils import load_bundle, load_data

meta = load_bundle()["meta"]
eda = meta["eda"]
data = load_data()

st.title("Customer insights")
st.caption(f"Observed churn rates across {eda['n_rows']:,} customers. The dashed line marks the overall rate "
           f"of {eda['churn_rate']:.1%}.")

with st.container(horizontal=True):
    st.metric("Customers", f"{eda['n_rows']:,}", border=True)
    st.metric("Churned", f"{int(data['Exited'].sum()):,}", border=True)
    st.metric("Overall churn rate", f"{eda['churn_rate']:.1%}", border=True)
    st.metric("Inactive members", f"{(data['IsActiveMember'] == 0).mean():.1%}", border=True)


def rate_chart(key: str, title: str, label_map: dict | None = None):
    d = pd.DataFrame(eda[key])
    if label_map:
        d["group"] = d["group"].map(lambda g: label_map.get(g, g))
    d = d.rename(columns={"group": title, "churn_rate": "Churn rate", "n": "Customers"})
    top = d.loc[d["Churn rate"].idxmax(), title]
    d["Label"] = (d["Churn rate"] * 100).round().astype(int).astype(str) + "%"
    st.echarts_chart({
        "title": {"text": f"By {title.lower()}", "textStyle": {"fontSize": 14}},
        "tooltip": {"trigger": "axis"}, "dataset": {"source": d},
        "xAxis": {"type": "category", "axisLabel": {"interval": 0}},
        "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
        "series": [{"type": "bar", "encode": {"x": title, "y": "Churn rate", "tooltip": ["Churn rate", "Customers"]},
                    "label": {"show": True, "position": "top", "formatter": "{@Label}"},
                    "markLine": {"symbol": "none", "data": [{"yAxis": eda["churn_rate"], "name": "Overall"}],
                                 "label": {"show": False}}}],
    }, height=280, alt=f"Churn rate by {title.lower()}, highest for {top}")


st.subheader("Engagement and products")
c1, c2, c3 = st.columns(3)
with c1, st.container(border=True):
    rate_chart("by_NumOfProducts", "Products held", {"1.0": "1", "2.0": "2", "3.0": "3", "4.0": "4"})
with c2, st.container(border=True):
    rate_chart("by_IsActiveMember", "Engagement", {"0": "Inactive", "1": "Active", "0.0": "Inactive", "1.0": "Active"})
with c3, st.container(border=True):
    pe = pd.DataFrame(eda["products_x_engagement"]).T.reset_index(names="Products held")
    pe["Products held"] = pe["Products held"].str.replace(".0", "", regex=False)
    st.echarts_chart({
        "title": {"text": "Products x engagement", "textStyle": {"fontSize": 14}},
        "legend": {"bottom": 0}, "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "grid": {"bottom": 50}, "dataset": {"source": pe}, "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
        "series": [{"type": "bar", "name": "Active", "encode": {"x": "Products held", "y": "Active"}},
                   {"type": "bar", "name": "Inactive", "encode": {"x": "Products held", "y": "Inactive"}}],
    }, height=280, alt="Inactive members churn more at every product count; two products is lowest risk")

st.subheader("Relationship and finances")
c1, c2, c3 = st.columns(3)
with c1, st.container(border=True):
    rate_chart("by_TenureBand", "Tenure band")
with c2, st.container(border=True):
    rate_chart("by_BalanceBand", "Balance band")
with c3, st.container(border=True):
    rate_chart("by_HasCrCard", "Credit card", {"0": "No", "1": "Yes", "0.0": "No", "1.0": "Yes"})

st.subheader("Demographics")
c1, c2, c3 = st.columns(3)
with c1, st.container(border=True):
    rate_chart("by_AgeBand", "Age band")
with c2, st.container(border=True):
    rate_chart("by_Geography", "Geography")
with c3, st.container(border=True):
    rate_chart("by_Gender", "Gender")

with st.container(border=True):
    st.subheader("Key takeaways")
    st.markdown(
        "- **Product count is non-linear.** Two products is the sweet spot (≈8% churn). One product sits near 28%, "
        "and three or four products churn at 83–100%, a sign of poor product fit rather than loyalty.\n"
        "- **Engagement roughly halves churn.** Active members churn at ≈14% versus ≈27% for inactive members, "
        "and the gap holds at every product count.\n"
        "- **Tenure and credit card ownership barely matter.** Relationship length alone does not build loyalty; "
        "what the customer *does* with the bank matters more.\n"
        "- **Age 45–60 and Germany are the main demographic hotspots**, useful for targeting but not levers the "
        "bank controls.")
