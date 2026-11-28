import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pipeline import CATEGORICAL, clean, predict_price, train_model

st.set_page_config(page_title="HomeValue", page_icon="🏠", layout="wide")


@st.cache_data
def load(file):
    return pd.read_csv(file)


@st.cache_data
def build(df_raw):
    df, log, info = clean(df_raw)
    model, sel, metrics, test = train_model(df)
    return df, log, info, model, sel, metrics, test


with st.sidebar:
    st.title("🏠 HomeValue")
    page = st.radio("Page", ["Estimator", "Data", "Model", "Pipeline"], label_visibility="collapsed")
    up = st.file_uploader("Use your own CSV", type="csv", help="Same columns as HousePrices.csv")
    st.caption("Estimates are a guide, not an appraisal.")

try:
    df_raw = load(up if up else "data/HousePrices.csv")
    df, log, info, model, sel, m, test = build(df_raw)
except Exception as e:
    st.error(f"Could not read this file: {e}. Check that it has the same columns as HousePrices.csv.")
    st.stop()

money = lambda x: f"${x:,.0f}"

if page == "Estimator":
    st.title("What is this house worth?")
    left, right = st.columns([1, 1.1], gap="large")
    with left:
        lot = st.slider("Lot size (sq ft)", int(df.lotsize.min()), int(df.lotsize.max()), 5000, 50)
        c1, c2 = st.columns(2)
        bed = c1.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], 2)
        bath = c2.selectbox("Bathrooms", [1, 2, 3, 4])
        sto = c1.selectbox("Stories", [1, 2, 3, 4], 1)
        gar = c2.selectbox("Garage spaces", [0, 1, 2, 3], 1)
        labels = {"driveway": "Driveway", "recreation": "Recreation room", "fullbase": "Full basement",
                  "gasheat": "Gas heating", "aircon": "Air conditioning", "prefer": "Preferred area"}
        flags = {k: int(st.toggle(v, value=(k == "driveway"))) for k, v in labels.items()}
    vals = dict(lotsize=lot, bedrooms=bed, bathrooms=bath, stories=sto, garage=gar, **flags)
    p = predict_price(model, sel, vals)
    with right:
        st.metric("Estimated price", money(p))
        st.write(f"Likely between **{money(max(p - m['rmse'], 0))}** and **{money(p + m['rmse'])}**.")
        st.caption("The range is the model’s typical error (RMSE) on unseen homes.")
        base = alt.Chart(df).mark_bar(color="#7fb3ab").encode(
            alt.X("price:Q", bin=alt.Bin(maxbins=20), title="Price"), alt.Y("count()", title="Homes"))
        mark = alt.Chart(pd.DataFrame({"p": [p]})).mark_rule(color="#d9822b", size=3).encode(x="p:Q")
        st.altair_chart(base + mark, width="stretch")
        st.caption("Orange line: your estimate against all homes in the data.")

elif page == "Data":
    st.title("The data")
    a, b, c = st.columns(3)
    a.metric("Homes", len(df)); b.metric("Average price", money(df.price.mean())); c.metric("Price outliers", info["outliers"])
    x, y = st.columns(2)
    x.subheader("Bedrooms"); x.bar_chart(df.bedrooms.value_counts().sort_index())
    y.subheader("Lot size")
    y.altair_chart(alt.Chart(df).mark_bar(color="#0e5c57").encode(alt.X("lotsize:Q", bin=alt.Bin(maxbins=20), title="Sq ft"), alt.Y("count()")), width="stretch")
    st.subheader("Price against a feature")
    feat = st.selectbox("Feature", ["bedrooms", "bathrooms", "garage", "stories", "lotsize"])
    st.altair_chart(alt.Chart(df).mark_circle(size=40, opacity=0.5, color="#0e5c57").encode(
        alt.X(f"{feat}:Q"), alt.Y("price:Q"), tooltip=[feat, "price"]), width="stretch")
    st.subheader("Homes")
    bf = st.multiselect("Filter by bedrooms", sorted(df.bedrooms.unique()))
    shown = df[df.bedrooms.isin(bf)] if bf else df
    st.dataframe(shown, width="stretch", hide_index=True)
    st.download_button("Download cleaned data", df.to_csv(index=False), "df_log.csv", "text/csv")

elif page == "Model":
    st.title("The model")
    st.caption("Linear regression with stepwise AIC feature selection.")
    a, b, c, d = st.columns(4)
    a.metric("Test fit (R²)", f"{m['r2_test']:.3f}"); b.metric("Typical error (RMSE)", money(m["rmse"]))
    c.metric("Average miss (MAE)", money(m["mae"])); d.metric("Features kept", f"{len(sel)} of 11")
    st.write(f"Training fit R² is {m['r2_train']:.3f} (adjusted {m['adj_r2']:.3f}). Trained on {m['n_train']} homes, tested on {m['n_test']}.")
    coef = model.params.drop("const").rename("effect").reset_index().rename(columns={"index": "feature"})
    coef = coef[coef.feature != "lotsize"].sort_values("effect", ascending=False)
    st.subheader("What adds to the price")
    st.altair_chart(alt.Chart(coef).mark_bar(color="#0e5c57").encode(
        alt.X("effect:Q", title="Added price ($)"), alt.Y("feature:N", sort="-x", title=None), tooltip=["feature", alt.Tooltip("effect:Q", format=",.0f")]), width="stretch")
    st.caption(f"Each bar is the change in price for one extra unit, or “yes”. Lot size adds {money(model.params['lotsize'] * 1000)} per extra 1,000 sq ft.")
    st.subheader("Predicted against actual (test homes)")
    lim = [float(test.price.min()), float(test.price.max())]
    pts = alt.Chart(test).mark_circle(opacity=0.6, color="#0e5c57").encode(alt.X("price:Q", title="Actual"), alt.Y("predicted:Q", title="Predicted"))
    line = alt.Chart(pd.DataFrame({"x": lim, "y": lim})).mark_line(color="#d9822b").encode(x="x:Q", y="y:Q")
    st.altair_chart(pts + line, width="stretch")
    with st.expander("Full regression summary"):
        st.text(model.summary().as_text())

else:
    st.title("How the data was prepared")
    for i, (step, detail) in enumerate(log, 1):
        st.markdown(f"**{i}. {step}**  \n{detail}")
    st.markdown(f"**{len(log) + 1}. Split and select**  \n80% of homes train the model, 20% test it. Stepwise AIC keeps {len(sel)} of 11 features.")
