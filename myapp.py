# app.py — Streamlit Forecasting (Prophet & SARIMAX)
# --------------------------------------------------
# • Upload CSV (date, demand; optional: price, promo)
# • Split: last N periods as test
# • Models: Prophet or SARIMAX
# • Metrics on test: MAE, RMSE, MAPE
# • Interactive Plotly charts
# • AI explanation using Groq LLM
# • Download forecast CSV

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

# -------------------------------
# Prophet (optional)
# -------------------------------
try:
    from prophet import Prophet
    HAVE_PROPHET = True
except Exception:
    try:
        from fbprophet import Prophet
        HAVE_PROPHET = True
    except Exception:
        HAVE_PROPHET = False

# -------------------------------
# Groq LLM
# -------------------------------
from groq import Groq

GROQ_API_KEY = st.secrets.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("Groq API key missing in Streamlit secrets")
    st.stop()

groq_client = Groq(api_key=GROQ_API_KEY)

# -------------------------------
# Page setup
# -------------------------------
st.set_page_config(page_title="Demand Forecasting", layout="wide")
st.title("📈 Demand Forecasting (SARIMAX / Prophet)")

# -------------------------------
# Helper functions
# -------------------------------
def infer_freq(idx: pd.DatetimeIndex) -> str:
    f = pd.infer_freq(idx)
    return f if f else "M"

@st.cache_data(show_spinner=False)
def read_csv(upload, date_col, y_col):
    df = pd.read_csv(upload)
    if date_col not in df.columns or y_col not in df.columns:
        raise ValueError("Date or demand column missing.")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce")
    df = df.dropna(subset=[date_col, y_col])
    df = df.sort_values(date_col).set_index(date_col)
    return df

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def mape(y_true, y_pred):
    arr = (np.abs((y_true - y_pred) / y_true)).replace([np.inf, -np.inf], np.nan)
    return float(np.nanmean(arr) * 100)

# -------------------------------
# LLM explanation
# -------------------------------
@st.cache_data(show_spinner=False)
def explain_with_llm(model_choice, freq, train, test, forecast, mae, rmse, mape, exog_cols):

    prompt = f"""
You are a senior demand forecasting consultant.

Model used: {model_choice}
Data frequency: {freq}

Training period: {train.index.min().date()} to {train.index.max().date()}
Test period: {test.index.min().date()} to {test.index.max().date()}

Accuracy:
MAE: {mae:.2f}
RMSE: {rmse:.2f}
MAPE: {mape:.2f}%

Exogenous variables: {exog_cols if exog_cols else "None"}

Recent forecast:
{forecast.tail(6).to_string()}

Explain:
1. Trend and seasonality
2. Forecast reliability
3. Risks or anomalies
4. Business recommendations

Use simple business language.
"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a demand forecasting expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=300
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"LLM Error: {e}"

# -------------------------------
# Sidebar
# -------------------------------
with st.sidebar:
    st.header("1️⃣ Data")
    upload = st.file_uploader("Upload CSV", type=["csv"], key="csv_main")
    date_col = st.text_input("Date column", "date")
    y_col = st.text_input("Demand column", "demand")

    st.header("2️⃣ Split")
    holdout = st.number_input("Test size (last N)", 1, 120, 12)

    st.header("3️⃣ Model")
    models = ["SARIMAX"] + (["Prophet"] if HAVE_PROPHET else [])
    model_choice = st.selectbox("Choose model", models)

    if model_choice == "SARIMAX":
        p = st.number_input("p", 0, 5, 1)
        d = st.number_input("d", 0, 2, 1)
        q = st.number_input("q", 0, 5, 1)
        P = st.number_input("P", 0, 5, 1)
        D = st.number_input("D", 0, 2, 1)
        Q = st.number_input("Q", 0, 5, 1)
        m = st.number_input("Seasonal period (m)", 1, 366, 12)
    else:
        seasonality_mode = st.selectbox("Seasonality mode", ["multiplicative", "additive"])
        cps = st.slider("Changepoint prior scale", 0.01, 1.0, 0.5)

    st.header("4️⃣ Forecast")
    future_h = st.number_input("Future horizon", 0, 60, 0)

if upload is None:
    st.info("⬅️ Upload a CSV to begin")
    st.stop()

# -------------------------------
# Load & prepare data
# -------------------------------
df_raw = read_csv(upload, date_col, y_col)

exog_cols = [c for c in ["price", "promo"] if c in df_raw.columns]
freq = infer_freq(df_raw.index)

agg = {y_col: "sum"}
for c in exog_cols:
    agg[c] = "mean"

df = df_raw.resample(freq).agg(agg)

if len(df) < holdout + 12:
    st.warning("Not enough data history.")
    st.stop()

train = df.iloc[:-holdout]
test = df.iloc[-holdout:]

# -------------------------------
# Forecasting
# -------------------------------
def fit_predict_sarimax(train, test, extra_h, order, seas, freq, exog_cols):
    exog_train = train[exog_cols] if exog_cols else None
    exog_test = test[exog_cols] if exog_cols else None

    model = SARIMAX(
        train[y_col],
        order=order,
        seasonal_order=seas,
        exog=exog_train,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fit = model.fit(disp=False)

    steps = len(test) + extra_h

    if exog_cols:
        last = exog_test.iloc[-1:] if len(exog_test) else exog_train.iloc[-1:]
        future_exog = pd.concat(
            [exog_test, pd.DataFrame(np.repeat(last.values, extra_h, axis=0), columns=exog_cols)],
            ignore_index=True
        )
    else:
        future_exog = None

    fc = fit.forecast(steps=steps, exog=future_exog)
    idx = pd.date_range(train.index[-1], periods=steps + 1, freq=freq)[1:]
    return pd.DataFrame({"forecast": fc.values}, index=idx)

def fit_predict_prophet(train, test, extra_h, seasonality_mode, cps, freq, exog_cols):
    dfr = train.rename(columns={y_col: "y"}).copy()
    dfr["ds"] = dfr.index

    m = Prophet(
        seasonality_mode=seasonality_mode,
        changepoint_prior_scale=cps
    )

    for c in exog_cols:
        m.add_regressor(c)

    m.fit(dfr[["ds", "y"] + exog_cols])

    future = m.make_future_dataframe(len(test) + extra_h, freq=freq, include_history=False)
    for c in exog_cols:
        future[c] = dfr[c].iloc[-1]

    fc = m.predict(future)
    return fc.set_index("ds")[["yhat"]].rename(columns={"yhat": "forecast"})

with st.spinner("Training & forecasting..."):
    if model_choice == "Prophet":
        fc = fit_predict_prophet(train, test, future_h, seasonality_mode, cps, freq, exog_cols)
    else:
        fc = fit_predict_sarimax(
            train, test, future_h,
            (p, d, q), (P, D, Q, m),
            freq, exog_cols
        )

# -------------------------------
# Metrics
# -------------------------------
actual = test[y_col]
pred = fc.iloc[:len(test)]["forecast"]

mae_val = mean_absolute_error(actual, pred)
rmse_val = rmse(actual, pred)
mape_val = mape(actual, pred)

c1, c2, c3 = st.columns(3)
c1.metric("MAE", f"{mae_val:.2f}")
c2.metric("RMSE", f"{rmse_val:.2f}")
c3.metric("MAPE", f"{mape_val:.2f}%")

# -------------------------------
# Plots
# -------------------------------
merged = pd.concat([train[y_col], test[y_col]]).rename("Actual")

fig = go.Figure()
fig.add_trace(go.Scatter(x=merged.index, y=merged, name="Actual"))
fig.add_trace(go.Scatter(x=fc.index, y=fc["forecast"], name="Forecast"))

fig.add_vrect(
    x0=test.index.min(),
    x1=test.index.max(),
    fillcolor="LightSalmon",
    opacity=0.3,
    line_width=0
)

st.plotly_chart(fig, use_container_width=True)

resid = actual - pred
fig2 = px.line(x=actual.index, y=resid, title="Residuals (Test)")
st.plotly_chart(fig2, use_container_width=True)

# -------------------------------
# AI Explanation
# -------------------------------
st.subheader("🧠 AI Forecast Explanation")

if st.button("Explain forecast in words"):
    with st.spinner("Generating explanation..."):
        explanation = explain_with_llm(
            model_choice, freq, train, test, fc,
            mae_val, rmse_val, mape_val, exog_cols
        )
    st.markdown(explanation)

# -------------------------------
# Download
# -------------------------------
out = fc.copy()
out.index.name = "date"
st.download_button(
    "⬇️ Download forecast CSV",
    out.reset_index().to_csv(index=False),
    file_name="forecast_output.csv",
    mime="text/csv"
)

st.divider()
