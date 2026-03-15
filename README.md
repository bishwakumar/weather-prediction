# Weather AI

Two-stage weather prediction: user text → **BERT-CNN** → features (date, precipitation, temp_max, temp_min, wind, tweet_pred) → **stored in Elasticsearch** (for search) → **RNN** → weather (rain, sun, fog, drizzle).

## Setup

```bash
cd weather-ai
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional: to use the BERT-CNN model (instead of the built-in text fallback), install:

```bash
pip install tensorflow keras
```

**Elasticsearch:** BERT output, user name, and device id are indexed in Elasticsearch when a cluster is available (for search and to avoid duplicate data). Set `ELASTICSEARCH_URL` (default `http://localhost:9200`). If unset or the cluster is down, prediction still runs and data is kept in memory; when ES is running, data is stored in ES.

### Run Elasticsearch (to store data in Elasticsearch)

You need Docker installed ([Docker Desktop](https://www.docker.com/products/docker-desktop/)).

From the project folder:

```bash
chmod +x run_elasticsearch.sh
./run_elasticsearch.sh
```

Or run Elasticsearch directly with Docker:

```bash
docker run -d --name weather-ai-elasticsearch -p 9200:9200 -p 9300:9300 \
  -e "discovery.type=single-node" -e "xpack.security.enabled=false" \
  -e "ES_JAVA_OPTS=-Xms512m -Xmx512m" \
  docker.elastic.co/elasticsearch/elasticsearch:8.11.0
```

Then start the app; it will connect to `http://localhost:9200` and store data there.

## Run

```bash
source .venv/bin/activate
python app.py
```

Then open **http://localhost:5050** in your browser.

The default page shows **current Seattle weather** from the dataset. Inside the weather card, **“Add insight”** (with a + icon) opens a form to enter your name and weather thoughts. Your **name** and a **device id** (stored in the browser) are sent with each submission and stored in Elasticsearch to avoid duplicate data. Your input is sent to BERT-CNN → Elasticsearch → RNN and the prediction is shown.

## Project layout

- **app.py** — Flask backend: `/` serves the UI, `POST /api/predict` runs the pipeline (BERT → Elasticsearch → RNN).
- **elastic_store.py** — Indexes BERT features in Elasticsearch (index `weather_features`) for search; optional if ES is unavailable.
- **models.py** — Loads `bert_cnn_weather1.pkl` and `rnn_fin_weather.pkl`; BERT-CNN fallback when Keras is missing.
- **static/index.html** — Frontend: current Seattle weather card with an “Add insight” (+) button inside the card; modal asks for name and weather thoughts; device id is stored in localStorage and sent with submissions.
- **seattle_weather_fin.csv** — Reference data format (date, precipitation, temp_max, temp_min, wind, tweet_pred, weather).
- **bert_cnn_weather1.pkl** — Text → 6 features (requires Keras if used).
- **rnn_fin_weather.pkl** — 5 features (no date) → weather class.

## Viewing stored data in Elasticsearch

**1. From the app (easiest)**  
With the app and Elasticsearch running:

- **User input data only:** `http://localhost:5050/api/insights/user-input` or `curl http://localhost:5050/api/insights/user-input`
- **BERT-CNN output only:** `http://localhost:5050/api/insights/bert-output` or `curl http://localhost:5050/api/insights/bert-output`
- **Both combined:** `http://localhost:5050/api/insights`

Optional: `?size=20` to limit results (default 50, max 100).

**2. Directly from Elasticsearch**  
If Elasticsearch is on `http://localhost:9200`:

```bash
# List recent documents in the weather_features index
curl -s "http://localhost:9200/weather_features/_search?pretty" -H "Content-Type: application/json" -d '{"size": 20, "sort": [{"indexed_at": "desc"}]}'
```

**3. Kibana**  
If you use Kibana (e.g. with Elastic Stack), add the index pattern `weather_features` and use **Discover** to browse and filter the stored insights (date, precipitation, temp_max, temp_min, wind, tweet_pred, user_input, user_name, device_id, indexed_at).

## API

- `GET /` — Serves the web UI (current Seattle weather card with “Add insight” inside).
- `GET /api/insights/user-input` — User input data only: user_input, user_name, device_id, indexed_at. Query: `size` (default 50, max 100).
- `GET /api/insights/bert-output` — BERT-CNN (bert_cnn_weather1.pkl) output only: date, precipitation, temp_max, temp_min, wind, tweet_pred, indexed_at. Query: `size` (default 50, max 100).
- `GET /api/insights` — Full stored insights (user input + BERT-CNN output combined). Query: `size` (default 50, max 100).
- `GET /api/weather/current` — Current Seattle weather (latest row from dataset).
- `GET /api/health` — `{ "status": "ok", "bert_loaded": true|false, "elasticsearch_connected": true|false }`.
- `POST /api/predict` — Body: `{ "input": "user text", "user_name": "name", "device_id": "id" }`. User name and device id are stored in Elasticsearch. Response: `{ "features": {...}, "weather": "rain"|"sun"|"fog"|"drizzle", "indexed_id": "<es doc id or null>" }`.
