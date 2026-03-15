"""
Weather prediction API: user text -> BERT-CNN -> features -> RNN -> weather (rain/sun/fog/drizzle).
"""
import os
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

STATIC_DIR = Path(__file__).resolve().parent / "static"

from models import (
    load_bert_cnn,
    load_rnn,
    bert_predict,
    rnn_predict,
    get_current_seattle_weather,
)
from elastic_store import index_weather_features, get_es_client, search_weather_features

app = Flask(__name__)
CORS(app)

# Load models once at startup
BERT_MODEL = None
RNN_MODEL = None


def init_models():
    global BERT_MODEL, RNN_MODEL
    try:
        BERT_MODEL = load_bert_cnn()
    except Exception:
        BERT_MODEL = None
    RNN_MODEL = load_rnn()


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "bert_loaded": BERT_MODEL is not None,
        "elasticsearch_connected": get_es_client() is not None,
    })


# Fields produced by BERT-CNN and stored in Elasticsearch (same as seattle_weather_fin.csv columns minus weather)
BERT_OUTPUT_FIELDS = ("date", "precipitation", "temp_max", "temp_min", "wind", "tweet_pred")


def _get_stored_docs(size: int):
    """Fetch recent documents from Elasticsearch. size clamped to 1–100."""
    size = min(max(1, size), 100)
    return search_weather_features(size=size)


@app.route("/api/insights/user-input", methods=["GET"])
def list_user_input():
    """
    List user input data stored in Elasticsearch (what users submitted).
    Returns: user_input, user_name, device_id, indexed_at per record.
    Query params: size (default 50, max 100).
    """
    size = request.args.get("size", 50, type=int)
    docs = _get_stored_docs(size)
    items = [
        {
            "user_input": doc.get("user_input"),
            "user_name": doc.get("user_name"),
            "device_id": doc.get("device_id"),
            "indexed_at": doc.get("indexed_at"),
        }
        for doc in docs
    ]
    return jsonify({"count": len(items), "data": items})


@app.route("/api/insights/bert-output", methods=["GET"])
def list_bert_output():
    """
    List BERT-CNN output data (from bert_cnn_weather1.pkl) stored in Elasticsearch.
    Returns: date, precipitation, temp_max, temp_min, wind, tweet_pred per record.
    Query params: size (default 50, max 100).
    """
    size = request.args.get("size", 50, type=int)
    docs = _get_stored_docs(size)
    items = [
        {
            **{k: doc.get(k) for k in BERT_OUTPUT_FIELDS if k in doc},
            "indexed_at": doc.get("indexed_at"),
        }
        for doc in docs
    ]
    return jsonify({"count": len(items), "data": items})


@app.route("/api/insights", methods=["GET"])
def list_insights():
    """
    List full stored insights (user input + BERT-CNN output combined).
    Query params: size (default 50), optional filters.
    """
    size = request.args.get("size", 50, type=int)
    hits = _get_stored_docs(size)
    insights = []
    for doc in hits:
        bert_output = {k: doc.get(k) for k in BERT_OUTPUT_FIELDS if k in doc}
        insights.append({
            "bert_cnn_output": bert_output,
            "user_input": doc.get("user_input"),
            "user_name": doc.get("user_name"),
            "device_id": doc.get("device_id"),
            "indexed_at": doc.get("indexed_at"),
        })
    return jsonify({
        "count": len(insights),
        "insights": insights,
    })


def _format_weather_for_card(doc: dict) -> dict:
    """Format a stored doc (or CSV row) for the current-weather card. Date as dd-mm-yyyy."""
    date_val = doc.get("date") or ""
    if len(date_val) == 10 and date_val[4] == "-" and date_val[7] == "-":
        date_val = f"{date_val[8:10]}-{date_val[5:7]}-{date_val[:4]}"
    return {
        "date": date_val,
        "precipitation": doc.get("precipitation"),
        "temp_max": doc.get("temp_max"),
        "temp_min": doc.get("temp_min"),
        "wind": doc.get("wind"),
        "weather": (doc.get("weather") or "sun").strip().lower(),
    }


@app.route("/api/weather/current", methods=["GET"])
def current_weather():
    """
    Current weather from latest stored record (ES/memory) after RNN.
    Weather is always from rnn_fin_weather.pkl (rain, sun, fog, drizzle).
    If no stored data, fall back to latest CSV row with RNN-derived weather.
    """
    stored = _get_stored_docs(1)
    if stored:
        doc = stored[0]
        return jsonify(_format_weather_for_card(doc))
    csv_row = get_current_seattle_weather()
    if csv_row is None:
        return jsonify({"error": "No weather data available"}), 503
    features = {
        "date": csv_row.get("date", ""),
        "precipitation": csv_row.get("precipitation", 0),
        "temp_max": csv_row.get("temp_max", 0),
        "temp_min": csv_row.get("temp_min", 0),
        "wind": csv_row.get("wind", 0),
        "tweet_pred": 1,
    }
    weather = rnn_predict(RNN_MODEL, features)
    csv_row["weather"] = weather
    return jsonify(_format_weather_for_card(csv_row))


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Request body: { "input": "user text", "user_name": "name", "device_id": "id" }
    user_name and device_id are stored in Elasticsearch to avoid duplicate data.
    Response: {
      "features": { "date", "precipitation", "temp_max", "temp_min", "wind", "tweet_pred" },
      "weather": "rain" | "sun" | "fog" | "drizzle"
    }
    """
    data = request.get_json() or {}
    user_input = (data.get("input") or "").strip()
    user_name = (data.get("user_name") or "").strip()
    device_id = (data.get("device_id") or "").strip()

    if not user_input:
        return jsonify({"error": "Missing or empty 'input' field"}), 400
    if not user_name:
        return jsonify({"error": "Please enter your name"}), 400
    if not device_id:
        return jsonify({"error": "Missing device id. Please refresh and try again."}), 400

    try:
        features = bert_predict(BERT_MODEL, user_input)
        weather = rnn_predict(RNN_MODEL, features)
        # Store BERT output + RNN weather + user_name + device_id (ES / memory)
        doc_id = index_weather_features(
            features,
            user_input=user_input,
            user_name=user_name,
            device_id=device_id,
            weather=weather,
        )
        return jsonify({
            "features": features,
            "weather": weather,
            "indexed_id": doc_id,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Loading models...")
    init_models()
    print("BERT-CNN loaded:", BERT_MODEL is not None)
    print("RNN loaded: True")
    app.run(host="0.0.0.0", port=5050, debug=False)
