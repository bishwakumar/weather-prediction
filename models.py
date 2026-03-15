"""
Model loading and inference for weather prediction pipeline.
BERT-CNN: text -> date, precipitation, temp_max, temp_min, wind, tweet_pred
RNN: those features (same format as seattle_weather_fin.csv) -> weather (rain, sun, fog, drizzle)
"""
import os
import re
import pickle
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd
import numpy as np

# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent
BERT_MODEL_PATH = PROJECT_ROOT / "bert_cnn_weather1.pkl"
RNN_MODEL_PATH = PROJECT_ROOT / "rnn_fin_weather.pkl"
CSV_PATH = PROJECT_ROOT / "seattle_weather_fin.csv"

# Weather class order used by RNN (from training)
WEATHER_CLASSES = ["sun", "rain", "fog", "drizzle"]


class WeatherLSTM(nn.Module):
    """Stub class so we can unpickle rnn_fin_weather.pkl (saved from __main__.WeatherLSTM)."""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def _inject_weather_lstm():
    import sys
    sys.modules["__main__"].WeatherLSTM = WeatherLSTM


def load_bert_cnn():
    """Load BERT-CNN model. Returns None if keras/tensorflow not available or load fails."""
    try:
        import keras  # noqa: F401
    except ImportError:
        return None
    try:
        with open(BERT_MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        return model
    except Exception:
        return None


def load_rnn():
    """Load RNN model (requires WeatherLSTM in __main__)."""
    _inject_weather_lstm()
    with open(RNN_MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    model.eval()
    return model


def fallback_bert_predict(text: str):
    """
    Fallback when BERT-CNN is not available: parse user text for numbers and keywords
    to produce date, precipitation, temp_max, temp_min, wind, tweet_pred.
    """
    text_lower = (text or "").strip().lower()
    # Defaults (typical Seattle-like values)
    precipitation = 0.0
    temp_max = 18.0
    temp_min = 12.0
    wind = 3.0
    tweet_pred = 1  # 1=sun, 2=rain, 3=fog, 4=drizzle

    # "high X low Y" or "X°C" / "Y°C" pattern
    high_low = re.search(r"high\s*(\d+\.?\d*)\s*.*?low\s*(\d+\.?\d*)", text_lower)
    if high_low:
        t1, t2 = float(high_low.group(1)), float(high_low.group(2))
        if -10 <= t1 <= 50 and -10 <= t2 <= 50:
            temp_max, temp_min = max(t1, t2), min(t1, t2)
    # Precipitation: "X mm" or "Xmm"
    mm = re.search(r"(\d+\.?\d*)\s*mm", text_lower)
    if mm:
        precipitation = min(float(mm.group(1)), 100.0)
    # Wind: "wind X"
    wind_m = re.search(r"wind\s*(\d+\.?\d*)", text_lower)
    if wind_m:
        wind = min(float(wind_m.group(1)), 20.0)
    # Generic numbers as fallback
    numbers = re.findall(r"-?\d+\.?\d*", text_lower)
    if numbers and not high_low:
        floats = [float(n) for n in numbers]
        if len(floats) >= 1 and 0 <= floats[0] <= 50:
            temp_max = floats[0]
        if len(floats) >= 2 and -10 <= floats[1] <= 50:
            temp_min = min(floats[1], temp_max)
        if len(floats) >= 3 and 0 <= floats[2] <= 100 and not mm:
            precipitation = min(floats[2], 100.0)
        if len(floats) >= 4 and 0 <= floats[3] <= 20 and not wind_m:
            wind = floats[3]

    # Keywords for tweet_pred / weather hint
    if any(w in text_lower for w in ["rain", "rainy", "raining", "wet", "storm"]):
        tweet_pred = 2
    elif any(w in text_lower for w in ["fog", "foggy", "mist", "haze"]):
        tweet_pred = 3
    elif any(w in text_lower for w in ["drizzle", "drizzling", "light rain"]):
        tweet_pred = 4
    elif any(w in text_lower for w in ["sun", "sunny", "clear", "hot", "warm"]):
        tweet_pred = 1

    if "precip" in text_lower or "mm" in text_lower:
        for i, n in enumerate(numbers):
            if float(n) > 1 and float(n) < 200:
                precipitation = min(float(n), 100.0)
                break

    # Date: default today in DD-MM-YYYY
    today = datetime.now().strftime("%d-%m-%Y")
    return {
        "date": today,
        "precipitation": round(precipitation, 1),
        "temp_max": round(temp_max, 1),
        "temp_min": round(temp_min, 1),
        "wind": round(wind, 1),
        "tweet_pred": int(tweet_pred),
    }


def bert_predict(bert_model, text: str):
    """
    Run BERT-CNN on text. Returns dict with date, precipitation, temp_max, temp_min, wind, tweet_pred.
    If bert_model is None, uses fallback_bert_predict.
    """
    if bert_model is None:
        return fallback_bert_predict(text)

    # Assume BERT-CNN .predict() takes a list of strings and returns array of shape (n, 6)
    # with columns: date (or index), precipitation, temp_max, temp_min, wind, tweet_pred
    try:
        raw = bert_model.predict([text])
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if isinstance(raw, list):
            row = raw[0] if raw else []
        else:
            row = raw
        if len(row) >= 6:
            # If first column is date string, use it; else use default
            date_val = row[0]
            if isinstance(date_val, str) and re.match(r"\d{2}-\d{2}-\d{4}", date_val):
                date_str = date_val
            else:
                date_str = datetime.now().strftime("%d-%m-%Y")
            return {
                "date": date_str,
                "precipitation": round(float(row[1]), 1),
                "temp_max": round(float(row[2]), 1),
                "temp_min": round(float(row[3]), 1),
                "wind": round(float(row[4]), 1),
                "tweet_pred": int(row[5]),
            }
    except Exception:
        pass
    return fallback_bert_predict(text)


def rnn_predict(rnn_model, features: dict) -> str:
    """
    Run RNN on feature row (same columns as CSV minus weather).
    Input: precipitation, temp_max, temp_min, wind, tweet_pred (5 features; date not used by RNN).
    Returns weather label: sun, rain, fog, drizzle.
    """
    # RNN expects (batch, seq_len, 5): precipitation, temp_max, temp_min, wind, tweet_pred
    x = torch.tensor(
        [[
            features["precipitation"],
            features["temp_max"],
            features["temp_min"],
            features["wind"],
            float(features["tweet_pred"]),
        ]],
        dtype=torch.float32,
    ).unsqueeze(0)  # (1, 1, 5)
    with torch.no_grad():
        logits = rnn_model(x)
    idx = logits.argmax(dim=1).item()
    return WEATHER_CLASSES[idx] if 0 <= idx < len(WEATHER_CLASSES) else WEATHER_CLASSES[0]


def load_csv_reference():
    """Load CSV for schema/reference (optional)."""
    if CSV_PATH.exists():
        return pd.read_csv(CSV_PATH)
    return None


def get_current_seattle_weather():
    """
    Return the latest Seattle weather row from seattle_weather_fin.csv (by date).
    Used as default 'current conditions' on the frontend. Returns dict with
    date, precipitation, temp_max, temp_min, wind, tweet_pred, weather.
    """
    if not CSV_PATH.exists():
        return None
    df = pd.read_csv(CSV_PATH)
    if df.empty:
        return None
    # Parse date (dd-mm-yyyy) and take latest
    df["_parsed"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    df = df.dropna(subset=["_parsed"]).sort_values("_parsed", ascending=False)
    if df.empty:
        return None
    row = df.iloc[0]
    return {
        "date": str(row["date"]),
        "precipitation": float(row["precipitation"]),
        "temp_max": float(row["temp_max"]),
        "temp_min": float(row["temp_min"]),
        "wind": float(row["wind"]),
        "tweet_pred": int(row["tweet_pred"]),
        "weather": str(row["weather"]).strip().lower(),
    }
