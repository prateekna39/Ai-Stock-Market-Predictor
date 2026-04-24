# import os
# from datetime import datetime, timedelta

# import numpy as np
# import pandas as pd
# import yfinance as yf
# import streamlit as st
# import matplotlib.pyplot as plt
# import plotly.graph_objects as go  # for candlestick

# from keras.models import load_model
# from sklearn.preprocessing import MinMaxScaler
# from sklearn.metrics import mean_squared_error, mean_absolute_error

# # for loading .pkl models (SVR, Random Forest, XGBoost)
# import joblib
# from sklearn.svm import SVR as SKSVR  # ensure class is available when unpickling
# from sklearn.ensemble import RandomForestRegressor
# from xgboost import XGBRegressor

# # -------------------------------------------------------------------
# # CONFIG
# # -------------------------------------------------------------------
# # Default value – will be overridden by auto-detect based on model
# LOOKBACK = 60

# BASE_DIR = os.path.dirname(__file__)

# # Mapping of model names to type and file path
# MODEL_CONFIG = {
#     "LSTM": {
#         "type": "keras",
#         "path": os.path.join(BASE_DIR, "Stock Predictions Model.keras"),
#     },
#     "GRU": {
#         "type": "keras",
#         "path": os.path.join(BASE_DIR, "Stock Predictions Model GRU.keras"),
#     },
#     "SVR": {
#         "type": "sklearn",
#         "path": os.path.join(BASE_DIR, "Stock Predictions Model SVR.pkl"),
#     },
#     "Random Forest": {
#         "type": "sklearn",
#         "path": os.path.join(BASE_DIR, "Stock Predictions Model - Random Forest.pkl"),
#     },
#     "XGBoost": {
#         "type": "sklearn",
#         "path": os.path.join(BASE_DIR, "Stock Predictions Model XGBoost.pkl"),
#     },
# }

# # -------------------------------------------------------------------
# # STREAMLIT UI
# # -------------------------------------------------------------------
# st.title("📈 Stock Market Predictor + Buy / Sell / Hold + Forecasts")

# # Model selection dropdown
# selected_model_name = st.selectbox(
#     "Select Model:",
#     list(MODEL_CONFIG.keys()),
#     index=0,
# )

# model_info = MODEL_CONFIG[selected_model_name]

# # -------------------------------------------------------------------
# # LOAD MODEL
# # -------------------------------------------------------------------
# try:
#     if model_info["type"] == "keras":
#         model = load_model(model_info["path"])
#     else:  # sklearn / XGBoost
#         model = joblib.load(model_info["path"])
# except Exception as e:
#     st.error(f"❌ Error loading model '{selected_model_name}': {e}")
#     st.stop()

# # -------------------------------------------------------------------
# # AUTO-DETECT LOOKBACK FROM MODEL
# # -------------------------------------------------------------------
# # For Keras models: input_shape = (None, timesteps, features)
# if model_info["type"] == "keras":
#     try:
#         if hasattr(model, "input_shape") and len(model.input_shape) >= 3:
#             LOOKBACK = int(model.input_shape[1])
#     except Exception:
#         pass
# # For sklearn / XGBoost models: n_features_in_ = timesteps
# elif hasattr(model, "n_features_in_"):
#     try:
#         LOOKBACK = int(model.n_features_in_)
#     except Exception:
#         pass

# st.write(f"Using model: **{selected_model_name}** (lookback window: {LOOKBACK} days)")

# # -------------------------------------------------------------------
# # STOCK INPUT
# # -------------------------------------------------------------------
# stock = st.text_input("Enter Stock Symbol", "GOOG")

# # Last 10 years from today
# end_date = datetime.today()
# start_date = end_date - timedelta(days=365 * 10)

# st.write(
#     f"Fetching **{stock}** data from **{start_date.date()}** "
#     f"to **{end_date.date()}**..."
# )

# # -------------------------------------------------------------------
# # FETCH DATA
# # -------------------------------------------------------------------
# data = yf.download(
#     stock,
#     start=start_date.strftime("%Y-%m-%d"),
#     end=end_date.strftime("%Y-%m-%d"),
#     auto_adjust=True,
# )

# if data.empty:
#     st.error("❌ No data found for this symbol. Try another one.")
#     st.stop()

# st.subheader("🕯️ Candlestick Chart (Last 6 Months)")


# def _to_series(col_name: str) -> pd.Series:
#     """Ensure we always work with a 1-D Series even if DataFrame with one column."""
#     col = data[col_name]
#     if isinstance(col, pd.DataFrame):
#         return col.iloc[:, 0]
#     return col


# open_s = _to_series("Open")
# high_s = _to_series("High")
# low_s = _to_series("Low")
# close_s = _to_series("Close")

# candles = pd.DataFrame(
#     {
#         "Open": open_s,
#         "High": high_s,
#         "Low": low_s,
#         "Close": close_s,
#     }
# ).tail(126).dropna()

# if candles.empty:
#     st.warning("Not enough OHLC data to display candlestick chart.")
# else:
#     fig_candle = go.Figure(
#         data=[
#             go.Candlestick(
#                 x=candles.index,
#                 open=candles["Open"],
#                 high=candles["High"],
#                 low=candles["Low"],
#                 close=candles["Close"],
#                 name="Price",
#             )
#         ]
#     )
#     fig_candle.update_layout(
#         xaxis_title="Date",
#         yaxis_title="Price",
#         xaxis_rangeslider_visible=False,
#         template="plotly_white",
#     )
#     st.plotly_chart(fig_candle, use_container_width=True)

# # -------------------------------------------------------------------
# # CLOSE SERIES HANDLING
# # -------------------------------------------------------------------
# close_obj = data["Close"]
# if isinstance(close_obj, pd.DataFrame):
#     close_series = close_obj.iloc[:, 0]
# else:
#     close_series = close_obj

# data_close = close_series.to_frame(name="Close")

# # -------------------------------------------------------------------
# # TRAIN / TEST SPLIT
# # -------------------------------------------------------------------
# train_size = int(len(data_close) * 0.8)
# data_train = data_close[:train_size]
# data_test = data_close[train_size:]

# scaler = MinMaxScaler(feature_range=(0, 1))
# data_train_scaled = scaler.fit_transform(data_train)

# # -------------------------------------------------------------------
# # MOVING AVERAGE CHARTS
# # -------------------------------------------------------------------
# st.subheader("📉 Price vs Moving Averages")

# ma_50 = close_series.rolling(50).mean()
# ma_100 = close_series.rolling(100).mean()
# ma_200 = close_series.rolling(200).mean()

# # MA50
# fig1, ax1 = plt.subplots(figsize=(8, 5))
# ax1.plot(close_series, label="Price", color="green")
# ax1.plot(ma_50, label="MA50", color="red")
# ax1.set_title("Price vs MA50")
# ax1.legend()
# st.pyplot(fig1)

# # MA50 & MA100
# fig2, ax2 = plt.subplots(figsize=(8, 5))
# ax2.plot(close_series, label="Price", color="green")
# ax2.plot(ma_50, label="MA50", color="red")
# ax2.plot(ma_100, label="MA100", color="blue")
# ax2.set_title("Price vs MA50 & MA100")
# ax2.legend()
# st.pyplot(fig2)

# # MA100 & MA200
# fig3, ax3 = plt.subplots(figsize=(8, 5))
# ax3.plot(close_series, label="Price", color="green")
# ax3.plot(ma_100, label="MA100", color="red")
# ax3.plot(ma_200, label="MA200", color="blue")
# ax3.set_title("Price vs MA100 & MA200")
# ax3.legend()
# st.pyplot(fig3)

# # -------------------------------------------------------------------
# # PREPARE TEST DATA FOR MODEL (ONLY TEST)
# # -------------------------------------------------------------------
# past_window = data_train.tail(LOOKBACK)
# full_test = pd.concat([past_window, data_test], ignore_index=True)
# full_test_scaled = scaler.transform(full_test)

# x = []
# y = []

# for i in range(LOOKBACK, full_test_scaled.shape[0]):
#     x.append(full_test_scaled[i - LOOKBACK: i])
#     y.append(full_test_scaled[i, 0])

# x = np.array(x)        # shape: (samples, LOOKBACK, 1)
# y = np.array(y)

# is_keras = model_info["type"] == "keras"

# # -------------------------------------------------------------------
# # PREDICT ON TEST (FOR METRICS)
# # -------------------------------------------------------------------
# if is_keras:
#     x_input = x  # (samples, LOOKBACK, 1)
# else:
#     x_input = x.reshape(x.shape[0], x.shape[1])  # (samples, LOOKBACK)

# pred_scaled_raw = model.predict(x_input)
# pred_scaled = np.array(pred_scaled_raw).reshape(-1, 1)

# y_scaled = y.reshape(-1, 1)
# y_true = scaler.inverse_transform(y_scaled).reshape(-1)
# y_pred = scaler.inverse_transform(pred_scaled).reshape(-1)

# # -------------------------------------------------------------------
# # METRICS
# # -------------------------------------------------------------------
# st.subheader("📌 Model Evaluation (Test Set)")

# mse = mean_squared_error(y_true, y_pred)
# rmse = np.sqrt(mse)
# mae = mean_absolute_error(y_true, y_pred)
# mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
# approx_acc = 100 - mape

# st.write(f"**RMSE:** {rmse:.2f}")
# st.write(f"**MAE:** {mae:.2f}")
# st.write(f"**MAPE:** {mape:.2f}%")
# st.write(f"**Approx Accuracy:** {approx_acc:.2f}%")

# # -------------------------------------------------------------------
# # FULL 10-YEAR PREDICTIONS (TRAIN + TEST) FOR PLOTTING
# # -------------------------------------------------------------------
# full_scaled_all = scaler.transform(data_close)  # (N, 1)

# x_all = []
# y_all = []

# for i in range(LOOKBACK, full_scaled_all.shape[0]):
#     x_all.append(full_scaled_all[i - LOOKBACK: i])
#     y_all.append(full_scaled_all[i, 0])

# x_all = np.array(x_all)
# y_all = np.array(y_all)

# if is_keras:
#     x_all_input = x_all  # (samples, LOOKBACK, 1)
# else:
#     x_all_input = x_all.reshape(x_all.shape[0], x_all.shape[1])  # (samples, LOOKBACK)

# pred_all_scaled_raw = model.predict(x_all_input)
# pred_all_scaled = np.array(pred_all_scaled_raw).reshape(-1, 1)

# y_all_scaled = y_all.reshape(-1, 1)
# y_true_all = scaler.inverse_transform(y_all_scaled).reshape(-1)
# y_pred_all = scaler.inverse_transform(pred_all_scaled).reshape(-1)

# dates_all = data.index[LOOKBACK:]  # align with y_true_all

# # -------------------------------------------------------------------
# # ORIGINAL VS PREDICTED GRAPHS (BASED ON MODEL)
# # -------------------------------------------------------------------
# TRADING_DAYS_PER_YEAR = 252

# if selected_model_name in ["LSTM", "GRU"]:
#     # 🔹 For LSTM & GRU: show 10 years (or full available)
#     st.subheader("📈 Original vs Predicted Price (Last 10 Years)")

#     max_points_10y = min(TRADING_DAYS_PER_YEAR * 10, len(y_true_all))
#     dates_10y = dates_all[-max_points_10y:]
#     y_true_10y = y_true_all[-max_points_10y:]
#     y_pred_10y = y_pred_all[-max_points_10y:]

#     fig4, ax4 = plt.subplots(figsize=(10, 6))
#     ax4.plot(dates_10y, y_true_10y, label="Original Price", color="red")
#     ax4.plot(dates_10y, y_pred_10y, label="Predicted Price", color="green")
#     ax4.set_xlabel("Date")
#     ax4.set_ylabel("Price")
#     ax4.set_title(f"{stock} – Last 10 Years")
#     ax4.legend()
#     st.pyplot(fig4)

# else:
#     # 🔹 For SVR, Random Forest, XGBoost: show 2-year AND 10-year graphs

#     # --- Last 2 Years ---
#     st.subheader("📈 Original vs Predicted Price (Last 2 Years)")
#     max_points_2y = min(TRADING_DAYS_PER_YEAR * 2, len(y_true_all))
#     dates_2y = dates_all[-max_points_2y:]
#     y_true_2y = y_true_all[-max_points_2y:]
#     y_pred_2y = y_pred_all[-max_points_2y:]

#     fig4a, ax4a = plt.subplots(figsize=(10, 6))
#     ax4a.plot(dates_2y, y_true_2y, label="Original Price", color="red")
#     ax4a.plot(dates_2y, y_pred_2y, label="Predicted Price", color="green")
#     ax4a.set_xlabel("Date")
#     ax4a.set_ylabel("Price")
#     ax4a.set_title(f"{stock} – Last 2 Years")
#     ax4a.legend()
#     st.pyplot(fig4a)

#     # --- Last 10 Years (full period) ---
#     st.subheader("📈 Original vs Predicted Price (Last 10 Years)")
#     max_points_10y = min(TRADING_DAYS_PER_YEAR * 10, len(y_true_all))
#     dates_10y = dates_all[-max_points_10y:]
#     y_true_10y = y_true_all[-max_points_10y:]
#     y_pred_10y = y_pred_all[-max_points_10y:]

#     fig4b, ax4b = plt.subplots(figsize=(10, 6))
#     ax4b.plot(dates_10y, y_true_10y, label="Original Price", color="red")
#     ax4b.plot(dates_10y, y_pred_10y, label="Predicted Price", color="green")
#     ax4b.set_xlabel("Date")
#     ax4b.set_ylabel("Price")
#     ax4b.set_title(f"{stock} – Last 10 Years")
#     ax4b.legend()
#     st.pyplot(fig4b)

# # -------------------------------------------------------------------
# # NEXT-DAY PREDICTION
# # -------------------------------------------------------------------
# st.subheader("🔮 Next-Day Price Prediction & Signal")

# last_window = full_scaled_all[-LOOKBACK:]       # (LOOKBACK, 1)

# if is_keras:
#     next_input = last_window.reshape(1, LOOKBACK, 1)
# else:
#     next_input = last_window.reshape(1, LOOKBACK)

# next_pred_scaled_raw = model.predict(next_input)
# next_pred_scaled = np.array(next_pred_scaled_raw).reshape(-1, 1)
# next_pred_price = scaler.inverse_transform(next_pred_scaled)[0, 0]

# current_price = float(close_series.iloc[-1])
# next_pred_price = float(next_pred_price)

# st.write(f"**Current Price ({data.index[-1].date()}):** {current_price:.2f}")
# st.write(f"**Predicted Next-Day Price:** {next_pred_price:.2f}")

# change_pct = (next_pred_price - current_price) / current_price * 100

# # -------------------------------------------------------------------
# # CONFIDENCE SCORE
# # -------------------------------------------------------------------
# st.subheader("🎯 Confidence Score")

# signal_strength = abs(change_pct)

# if signal_strength >= 5:
#     confidence_label = "High"
# elif signal_strength >= 2:
#     confidence_label = "Medium"
# else:
#     confidence_label = "Low"

# st.write(f"**Predicted Change:** {change_pct:.2f}%")
# st.write(f"**Signal Strength / Confidence:** {confidence_label} ({signal_strength:.2f}% move expected)")

# # -------------------------------------------------------------------
# # TREND CLASSIFICATION
# # -------------------------------------------------------------------
# st.subheader("📡 Trend Classification")

# if change_pct > 1:
#     trend = "Bullish"
#     trend_desc = "Model expects price to move upward."
# elif change_pct < -1:
#     trend = "Bearish"
#     trend_desc = "Model expects price to move downward."
# else:
#     trend = "Sideways"
#     trend_desc = "Model expects only minor movement."

# st.write(f"**Trend:** {trend}")
# st.write(trend_desc)

# # -------------------------------------------------------------------
# # BUY / SELL / HOLD RECOMMENDATION
# # -------------------------------------------------------------------
# st.subheader("🧭 Buy / Sell / Hold Recommendation")

# threshold = 2.0  # ±2% threshold

# if change_pct > threshold:
#     signal = "BUY"
#     explanation = "Model expects a strong upward move (> 2%)."
#     signal_icon = "🟢"
# elif change_pct < -threshold:
#     signal = "SELL"
#     explanation = "Model expects a significant drop (> 2%)."
#     signal_icon = "🔴"
# else:
#     signal = "HOLD"
#     explanation = "Model expects only small movement (within ±2%)."
#     signal_icon = "🟠"

# st.markdown(f"## {signal_icon} Recommendation: **{signal}**")
# st.write(explanation)

# # -------------------------------------------------------------------
# # MULTI-DAY PRICE FORECAST
# # -------------------------------------------------------------------
# st.subheader("📅 Multi-Day Price Forecast")

# horizon = st.selectbox("Select forecast horizon (days):", [7, 30], index=0)

# history_scaled = full_scaled_all.copy()  # start from whole series
# future_scaled_vals = []

# for step in range(horizon):
#     window_scaled = history_scaled[-LOOKBACK:]  # (LOOKBACK, 1)

#     if is_keras:
#         window_input = window_scaled.reshape(1, LOOKBACK, 1)
#     else:
#         window_input = window_scaled.reshape(1, LOOKBACK)

#     step_pred_raw = model.predict(window_input)
#     step_pred_val = float(np.array(step_pred_raw).reshape(-1)[0])

#     future_scaled_vals.append(step_pred_val)
#     history_scaled = np.vstack([history_scaled, [[step_pred_val]]])

# future_scaled_arr = np.array(future_scaled_vals).reshape(-1, 1)
# future_prices = scaler.inverse_transform(future_scaled_arr).reshape(-1)

# last_date = data.index[-1]
# future_dates = [last_date + timedelta(days=i) for i in range(1, horizon + 1)]

# forecast_df = pd.DataFrame(
#     {"Date": future_dates, "Predicted Price": future_prices}
# )

# st.write("📄 Forecasted Prices:")
# st.dataframe(forecast_df.set_index("Date"))

# hist_days = 60
# hist_close = close_series.tail(hist_days)

# fig_forecast, axf = plt.subplots(figsize=(10, 6))
# axf.plot(hist_close.index, hist_close.values, label="Historical Price", color="blue")
# axf.plot(future_dates, future_prices, label=f"{horizon}-Day Forecast", color="orange", marker="o")
# axf.set_title(f"{stock} – Next {horizon} Days Forecast")
# axf.set_xlabel("Date")
# axf.set_ylabel("Price")
# axf.legend()
# st.pyplot(fig_forecast)



import os
from datetime import datetime, timedelta
from typing import List, Optional, Literal, Dict, Any
from fastapi.middleware.cors import CORSMiddleware

import numpy as np
import pandas as pd
import yfinance as yf

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import joblib
from sklearn.svm import SVR as SKSVR      # needed for unpickling
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------
LOOKBACK_DEFAULT = 60
TRADING_DAYS_PER_YEAR = 252

BASE_DIR = os.path.dirname(__file__)

MODEL_CONFIG = {
    "LSTM": {
        "type": "keras",
        "path": os.path.join(BASE_DIR, "Stock Predictions Model.keras"),
    },
    "GRU": {
        "type": "keras",
        "path": os.path.join(BASE_DIR, "Stock Predictions Model GRU.keras"),
    },
    "SVR": {
        "type": "sklearn",
        "path": os.path.join(BASE_DIR, "Stock Predictions Model SVR.pkl"),
    },
    "Random Forest": {
        "type": "sklearn",
        "path": os.path.join(BASE_DIR, "Stock Predictions Model - Random Forest.pkl"),
    },
    "XGBoost": {
        "type": "sklearn",
        "path": os.path.join(BASE_DIR, "Stock Predictions Model XGBoost.pkl"),
    },
}
import os
import math
from datetime import datetime, timedelta
from typing import List, Optional, Literal, Dict, Any

import numpy as np
import pandas as pd
import yfinance as yf

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel

from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import joblib
from sklearn.svm import SVR as SKSVR      # needed for unpickling
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------
LOOKBACK_DEFAULT = 60
TRADING_DAYS_PER_YEAR = 252

BASE_DIR = os.path.dirname(__file__)

MODEL_CONFIG = {
    "LSTM": {
        "type": "keras",
        "path": os.path.join(BASE_DIR, "Stock Predictions Model.keras"),
    },
    "GRU": {
        "type": "keras",
        "path": os.path.join(BASE_DIR, "Stock Predictions Model GRU.keras"),
    },
    "SVR": {
        "type": "sklearn",
        "path": os.path.join(BASE_DIR, "Stock Predictions Model SVR.pkl"),
    },
    "Random Forest": {
        "type": "sklearn",
        "path": os.path.join(BASE_DIR, "Stock Predictions Model - Random Forest.pkl"),
    },
    "XGBoost": {
        "type": "sklearn",
        "path": os.path.join(BASE_DIR, "Stock Predictions Model XGBoost.pkl"),
    },
}

MODEL_CACHE: Dict[str, Any] = {}

# -------------------------------------------------------------------
# Pydantic models
# -------------------------------------------------------------------
class Metrics(BaseModel):
    rmse: float
    mae: float
    mape: float
    approx_accuracy: float


class NextDayInfo(BaseModel):
    current_date: str
    current_price: float
    predicted_next_day_price: float
    change_pct: float
    confidence_label: str
    trend: str
    trend_description: str
    recommendation: Literal["BUY", "SELL", "HOLD"]
    recommendation_reason: str


class SeriesData(BaseModel):
    dates: List[str]
    values: List[Optional[float]]


class OriginalVsPred(BaseModel):
    dates: List[str]
    original: List[Optional[float]]
    predicted: List[Optional[float]]


class ForecastPoint(BaseModel):
    date: str
    predicted_price: float


class AnalyzeResponse(BaseModel):
    stock: str
    model: str
    lookback: int
    metrics: Metrics
    original_vs_pred_10y: OriginalVsPred
    original_vs_pred_2y: Optional[OriginalVsPred]
    next_day: NextDayInfo
    forecast: List[ForecastPoint]
    horizon_days: int
    candlestick: Dict[str, SeriesData]
    moving_averages: Dict[str, SeriesData]


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def clean_series_for_json(series: pd.Series) -> List[Optional[float]]:
    """Convert a pandas Series to a JSON-safe list (NaN/inf -> None)."""
    out: List[Optional[float]] = []
    for v in series:
        if v is None:
            out.append(None)
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            out.append(None)
            continue
        if math.isnan(f) or math.isinf(f):
            out.append(None)
        else:
            out.append(f)
    return out


def clean_list_for_json(arr: np.ndarray) -> List[Optional[float]]:
    """Convert a 1D numpy array to a JSON-safe list (NaN/inf -> None)."""
    out: List[Optional[float]] = []
    for v in arr:
        if v is None:
            out.append(None)
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            out.append(None)
            continue
        if math.isnan(f) or math.isinf(f):
            out.append(None)
        else:
            out.append(f)
    return out


def load_model_by_name(name: str):
    if name not in MODEL_CONFIG:
        raise HTTPException(status_code=400, detail=f"Unknown model '{name}'")

    if name in MODEL_CACHE:
        return MODEL_CACHE[name]

    info = MODEL_CONFIG[name]
    model_type = info["type"]
    path = info["path"]

    try:
        if model_type == "keras":
            mdl = load_model(path)
        else:
            mdl = joblib.load(path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading model '{name}': {e}")

    # Auto-detect lookback
    lookback = LOOKBACK_DEFAULT
    if model_type == "keras":
        try:
            if hasattr(mdl, "input_shape") and len(mdl.input_shape) >= 3:
                lookback = int(mdl.input_shape[1])
        except Exception:
            pass
    else:
        try:
            if hasattr(mdl, "n_features_in_"):
                lookback = int(mdl.n_features_in_)
        except Exception:
            pass

    MODEL_CACHE[name] = (mdl, model_type, lookback)
    return mdl, model_type, lookback


def to_series(df: pd.DataFrame, col_name: str) -> pd.Series:
    col = df[col_name]
    if isinstance(col, pd.DataFrame):
        return col.iloc[:, 0]
    return col


# -------------------------------------------------------------------
# FastAPI app + CORS
# -------------------------------------------------------------------
app = FastAPI(title="Stock Market Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------------------------------------------
# Routes
# -------------------------------------------------------------------
@app.get("/")
def root():
    return {"message": "Stock Market Predictor API is running."}


@app.get("/models")
def list_models():
    return {"models": list(MODEL_CONFIG.keys())}


@app.get("/analyze", response_model=AnalyzeResponse)
def analyze(
    stock: str = Query("GOOG", description="Stock ticker symbol"),
    model: str = Query("LSTM", description="Model name"),
    horizon: int = Query(7, description="Forecast horizon in days (7 or 30)"),
):
    if horizon not in (7, 30):
        raise HTTPException(status_code=400, detail="horizon must be 7 or 30")

    mdl, model_type, lookback = load_model_by_name(model)
    is_keras = model_type == "keras"

    # -------------------- Fetch 10 years of data --------------------
    end_date = datetime.today()
    start_date = end_date - timedelta(days=365 * 10)

    data = yf.download(
        stock,
        start=start_date.strftime("%Y-%m-%d"),
        end=end_date.strftime("%Y-%m-%d"),
        auto_adjust=True,
    )

    if data.empty:
        raise HTTPException(status_code=404, detail="No data found for this symbol")

    # Candlestick (last ~6 months)
    open_s = to_series(data, "Open")
    high_s = to_series(data, "High")
    low_s = to_series(data, "Low")
    close_s = to_series(data, "Close")

    candles = (
        pd.DataFrame(
            {
                "Open": open_s,
                "High": high_s,
                "Low": low_s,
                "Close": close_s,
            }
        )
        .tail(126)
        .dropna()
    )

    candlestick = {
        "open": SeriesData(
            dates=[d.isoformat() for d in candles.index],
            values=clean_series_for_json(candles["Open"]),
        ),
        "high": SeriesData(
            dates=[d.isoformat() for d in candles.index],
            values=clean_series_for_json(candles["High"]),
        ),
        "low": SeriesData(
            dates=[d.isoformat() for d in candles.index],
            values=clean_series_for_json(candles["Low"]),
        ),
        "close": SeriesData(
            dates=[d.isoformat() for d in candles.index],
            values=clean_series_for_json(candles["Close"]),
        ),
    }

    # Close series
    close_obj = data["Close"]
    close_series = close_obj.iloc[:, 0] if isinstance(close_obj, pd.DataFrame) else close_obj
    data_close = close_series.to_frame(name="Close")

    # -------------------- Train / test split --------------------
    train_size = int(len(data_close) * 0.8)
    data_train = data_close[:train_size]
    data_test = data_close[train_size:]

    scaler = MinMaxScaler(feature_range=(0, 1))
    _ = scaler.fit_transform(data_train)

    # Moving averages on full history (with NaNs at start)
    ma_50 = close_series.rolling(50).mean()
    ma_100 = close_series.rolling(100).mean()
    ma_200 = close_series.rolling(200).mean()

    moving_averages = {
        "price": SeriesData(
            dates=[d.isoformat() for d in close_series.index],
            values=clean_series_for_json(close_series),
        ),
        "ma50": SeriesData(
            dates=[d.isoformat() for d in close_series.index],
            values=clean_series_for_json(ma_50),
        ),
        "ma100": SeriesData(
            dates=[d.isoformat() for d in close_series.index],
            values=clean_series_for_json(ma_100),
        ),
        "ma200": SeriesData(
            dates=[d.isoformat() for d in close_series.index],
            values=clean_series_for_json(ma_200),
        ),
    }

    # -------------------- Prepare test-only windows (metrics) --------------------
    past_window = data_train.tail(lookback)
    full_test = pd.concat([past_window, data_test], ignore_index=True)
    full_test_scaled = scaler.transform(full_test)

    x_test = []
    y_test = []

    for i in range(lookback, full_test_scaled.shape[0]):
        x_test.append(full_test_scaled[i - lookback : i])
        y_test.append(full_test_scaled[i, 0])

    x_test = np.array(x_test)
    y_test = np.array(y_test)

    if is_keras:
        x_input = x_test
    else:
        x_input = x_test.reshape(x_test.shape[0], x_test.shape[1])

    pred_scaled_raw = mdl.predict(x_input)
    pred_scaled = np.array(pred_scaled_raw).reshape(-1, 1)

    y_scaled = y_test.reshape(-1, 1)
    y_true = scaler.inverse_transform(y_scaled).reshape(-1)
    y_pred = scaler.inverse_transform(pred_scaled).reshape(-1)

    # -------------------- Metrics --------------------
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    approx_acc = float(100 - mape)

    metrics = Metrics(rmse=rmse, mae=mae, mape=mape, approx_accuracy=approx_acc)

    # -------------------- Full 10-year predictions (train + test) --------------------
    full_scaled_all = scaler.transform(data_close)

    x_all = []
    y_all = []

    for i in range(lookback, full_scaled_all.shape[0]):
        x_all.append(full_scaled_all[i - lookback : i])
        y_all.append(full_scaled_all[i, 0])

    x_all = np.array(x_all)
    y_all = np.array(y_all)

    if is_keras:
        x_all_input = x_all
    else:
        x_all_input = x_all.reshape(x_all.shape[0], x_all.shape[1])

    pred_all_scaled_raw = mdl.predict(x_all_input)
    pred_all_scaled = np.array(pred_all_scaled_raw).reshape(-1, 1)

    y_all_scaled = y_all.reshape(-1, 1)
    y_true_all = scaler.inverse_transform(y_all_scaled).reshape(-1)
    y_pred_all = scaler.inverse_transform(pred_all_scaled).reshape(-1)

    dates_all = data.index[lookback:]

    # 10-year window (or full)
    max_points_10y = min(TRADING_DAYS_PER_YEAR * 10, len(y_true_all))
    dates_10y = dates_all[-max_points_10y:]
    y_true_10y = y_true_all[-max_points_10y:]
    y_pred_10y = y_pred_all[-max_points_10y:]

    ovp_10y = OriginalVsPred(
        dates=[d.isoformat() for d in dates_10y],
        original=clean_list_for_json(y_true_10y),
        predicted=clean_list_for_json(y_pred_10y),
    )

    # 2-year window only for non-LSTM/GRU
    ovp_2y: Optional[OriginalVsPred] = None
    if model not in ("LSTM", "GRU"):
        max_points_2y = min(TRADING_DAYS_PER_YEAR * 2, len(y_true_all))
        dates_2y = dates_all[-max_points_2y:]
        y_true_2y = y_true_all[-max_points_2y:]
        y_pred_2y = y_pred_all[-max_points_2y:]
        ovp_2y = OriginalVsPred(
            dates=[d.isoformat() for d in dates_2y],
            original=clean_list_for_json(y_true_2y),
            predicted=clean_list_for_json(y_pred_2y),
        )

    # -------------------- Next-day prediction --------------------
    last_window = full_scaled_all[-lookback:]

    if is_keras:
        next_input = last_window.reshape(1, lookback, 1)
    else:
        next_input = last_window.reshape(1, lookback)

    next_pred_scaled_raw = mdl.predict(next_input)
    next_pred_scaled = np.array(next_pred_scaled_raw).reshape(-1, 1)
    next_pred_price = float(scaler.inverse_transform(next_pred_scaled)[0, 0])

    current_price = float(close_series.iloc[-1])
    current_date = data.index[-1]

    change_pct = float((next_pred_price - current_price) / current_price * 100)

    # Confidence
    signal_strength = abs(change_pct)
    if signal_strength >= 5:
        confidence_label = "High"
    elif signal_strength >= 2:
        confidence_label = "Medium"
    else:
        confidence_label = "Low"

    # Trend
    if change_pct > 1:
        trend = "Bullish"
        trend_desc = "Model expects price to move upward."
    elif change_pct < -1:
        trend = "Bearish"
        trend_desc = "Model expects price to move downward."
    else:
        trend = "Sideways"
        trend_desc = "Model expects only minor movement."

    # Recommendation
    threshold = 2.0
    if change_pct > threshold:
        rec = "BUY"
        rec_reason = "Model expects a strong upward move (> 2%)."
        icon = "🟢"
    elif change_pct < -threshold:
        rec = "SELL"
        rec_reason = "Model expects a significant drop (> 2%)."
        icon = "🔴"
    else:
        rec = "HOLD"
        rec_reason = "Model expects only small movement (within ±2%)."
        icon = "🟠"

    next_day_info = NextDayInfo(
        current_date=current_date.date().isoformat(),
        current_price=current_price,
        predicted_next_day_price=next_pred_price,
        change_pct=change_pct,
        confidence_label=confidence_label,
        trend=trend,
        trend_description=trend_desc,
        recommendation=rec,
        recommendation_reason=f"{icon} {rec_reason}",
    )

    # -------------------- Multi-day forecast --------------------
    history_scaled = full_scaled_all.copy()
    future_scaled_vals: List[float] = []

    for _ in range(horizon):
        window_scaled = history_scaled[-lookback:]
        if is_keras:
            window_input = window_scaled.reshape(1, lookback, 1)
        else:
            window_input = window_scaled.reshape(1, lookback)

        step_pred_raw = mdl.predict(window_input)
        step_pred_val = float(np.array(step_pred_raw).reshape(-1)[0])

        future_scaled_vals.append(step_pred_val)
        history_scaled = np.vstack([history_scaled, [[step_pred_val]]])

    future_scaled_arr = np.array(future_scaled_vals).reshape(-1, 1)
    future_prices = scaler.inverse_transform(future_scaled_arr).reshape(-1)

    last_date = data.index[-1]
    future_dates = [last_date + timedelta(days=i) for i in range(1, horizon + 1)]

    forecast = [
        ForecastPoint(date=d.date().isoformat(), predicted_price=float(p))
        for d, p in zip(future_dates, future_prices)
    ]

    # -------------------- Build response --------------------
    response = AnalyzeResponse(
        stock=stock,
        model=model,
        lookback=lookback,
        metrics=metrics,
        original_vs_pred_10y=ovp_10y,
        original_vs_pred_2y=ovp_2y,
        next_day=next_day_info,
        forecast=forecast,
        horizon_days=horizon,
        candlestick=candlestick,
        moving_averages=moving_averages,
    )

    return response
