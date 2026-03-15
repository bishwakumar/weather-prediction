"""
Store BERT-CNN output (date, precipitation, temp_max, temp_min, wind, tweet_pred)
in Elasticsearch for search optimization, then feed to RNN.
When Elasticsearch is unavailable, data is stored in memory so insight APIs still return it.
"""
import os
from datetime import datetime
from typing import Optional, List

# Index name for weather feature documents
WEATHER_FEATURES_INDEX = "weather_features"

# Optional: set ELASTICSEARCH_URL (e.g. http://localhost:9200) or leave unset to skip indexing
_es_client = None

# In-memory fallback when ES is not connected (so insight APIs still show stored data)
_memory_store: List[dict] = []


def get_es_client():
    """Return Elasticsearch client or None if disabled/unavailable."""
    global _es_client
    if _es_client is not None:
        return _es_client
    url = os.environ.get("ELASTICSEARCH_URL", "http://localhost:9200").strip()
    if not url:
        return None
    try:
        from elasticsearch import Elasticsearch
        client = Elasticsearch(url)
        if not client.ping():
            return None
        _es_client = client
        return _es_client
    except Exception:
        return None


def ensure_index(client) -> bool:
    """Create index with mapping optimized for search (numeric range, date, keyword)."""
    try:
        exists = client.indices.exists(index=WEATHER_FEATURES_INDEX)
    except Exception:
        return False
    if exists:
        return True
    try:
        # Support both pre-8 and 8.x style (body vs mappings/settings)
        kwargs = {
            "index": WEATHER_FEATURES_INDEX,
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "date": {"type": "date"},
                    "precipitation": {"type": "float"},
                    "temp_max": {"type": "float"},
                    "temp_min": {"type": "float"},
                    "wind": {"type": "float"},
                    "tweet_pred": {"type": "integer"},
                    "user_input": {"type": "text", "analyzer": "standard"},
                    "user_name": {"type": "keyword"},
                    "device_id": {"type": "keyword"},
                    "indexed_at": {"type": "date"},
                    "weather": {"type": "keyword"},
                }
            },
        }
        client.indices.create(**kwargs)
    except Exception:
        try:
            client.indices.create(
                index=WEATHER_FEATURES_INDEX,
                body={
                    "settings": {"number_of_shards": 1, "number_of_replicas": 0},
                    "mappings": {
                        "properties": {
                            "date": {"type": "date"},
                            "precipitation": {"type": "float"},
                            "temp_max": {"type": "float"},
                            "temp_min": {"type": "float"},
                            "wind": {"type": "float"},
                            "tweet_pred": {"type": "integer"},
                            "user_input": {"type": "text", "analyzer": "standard"},
                            "user_name": {"type": "keyword"},
                            "device_id": {"type": "keyword"},
                            "indexed_at": {"type": "date"},
                            "weather": {"type": "keyword"},
                        }
                    },
                },
                ignore=400,
            )
        except Exception:
            pass
    return True


def index_weather_features(
    features: dict,
    user_input: Optional[str] = None,
    user_name: Optional[str] = None,
    device_id: Optional[str] = None,
    weather: Optional[str] = None,
) -> Optional[str]:
    """
    Store BERT-CNN output + RNN weather in Elasticsearch.
    weather: from rnn_fin_weather.pkl (rain, sun, fog, drizzle).
    Returns document _id if indexed, or "memory".
    """
    # Build doc once (same for ES and memory)
    date_val = features.get("date", "")
    if date_val and len(date_val) == 10 and date_val[2] == "-" and date_val[5] == "-":
        try:
            dt = datetime.strptime(date_val, "%d-%m-%Y")
            date_iso = dt.strftime("%Y-%m-%d")
        except ValueError:
            date_iso = datetime.utcnow().strftime("%Y-%m-%d")
    else:
        date_iso = datetime.utcnow().strftime("%Y-%m-%d")
    doc = {
        "date": date_iso,
        "precipitation": float(features.get("precipitation", 0)),
        "temp_max": float(features.get("temp_max", 0)),
        "temp_min": float(features.get("temp_min", 0)),
        "wind": float(features.get("wind", 0)),
        "tweet_pred": int(features.get("tweet_pred", 1)),
        "indexed_at": datetime.utcnow().isoformat() + "Z",
    }
    if user_input:
        doc["user_input"] = user_input
    if user_name:
        doc["user_name"] = user_name.strip()
    if device_id:
        doc["device_id"] = device_id.strip()
    if weather:
        doc["weather"] = str(weather).strip().lower()
    # Always store in memory first so insight APIs always have data
    _memory_store.append(doc)
    # Then try Elasticsearch
    client = get_es_client()
    if client:
        try:
            ensure_index(client)
            resp = client.index(
                index=WEATHER_FEATURES_INDEX,
                document=doc,
                refresh=True,
            )
            return resp.get("_id") if isinstance(resp, dict) else getattr(resp, "_id", None)
        except Exception:
            pass
    return "memory"


def search_weather_features(
    precipitation_min: Optional[float] = None,
    precipitation_max: Optional[float] = None,
    temp_max_min: Optional[float] = None,
    temp_max_max: Optional[float] = None,
    temp_min_min: Optional[float] = None,
    temp_min_max: Optional[float] = None,
    wind_min: Optional[float] = None,
    wind_max: Optional[float] = None,
    tweet_pred: Optional[int] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    query_text: Optional[str] = None,
    size: int = 10,
):
    """
    Search indexed weather features (for optimization / analytics).
    Returns list of hits or [] if ES unavailable.
    """
    client = get_es_client()
    if client:
        try:
            must = []
            if query_text:
                must.append({"match": {"user_input": {"query": query_text, "fuzziness": "AUTO"}}})
            if precipitation_min is not None:
                must.append({"range": {"precipitation": {"gte": precipitation_min}}})
            if precipitation_max is not None:
                must.append({"range": {"precipitation": {"lte": precipitation_max}}})
            if temp_max_min is not None:
                must.append({"range": {"temp_max": {"gte": temp_max_min}}})
            if temp_max_max is not None:
                must.append({"range": {"temp_max": {"lte": temp_max_max}}})
            if temp_min_min is not None:
                must.append({"range": {"temp_min": {"gte": temp_min_min}}})
            if temp_min_max is not None:
                must.append({"range": {"temp_min": {"lte": temp_min_max}}})
            if wind_min is not None:
                must.append({"range": {"wind": {"gte": wind_min}}})
            if wind_max is not None:
                must.append({"range": {"wind": {"lte": wind_max}}})
            if tweet_pred is not None:
                must.append({"term": {"tweet_pred": tweet_pred}})
            if date_from or date_to:
                r = {"date": {}}
                if date_from:
                    r["date"]["gte"] = date_from
                if date_to:
                    r["date"]["lte"] = date_to
                must.append({"range": r})
            body = {"size": size, "sort": [{"indexed_at": "desc"}]}
            if must:
                body["query"] = {"bool": {"must": must}}
            else:
                body["query"] = {"match_all": {}}
            resp = client.search(index=WEATHER_FEATURES_INDEX, body=body)
            hits = [hit["_source"] for hit in resp.get("hits", {}).get("hits", [])]
            if hits:
                return hits
        except Exception:
            pass
    # Fallback: return from in-memory store (when ES unavailable, or ES returned 0 hits)
    sorted_store = sorted(
        _memory_store,
        key=lambda d: d.get("indexed_at") or "",
        reverse=True,
    )
    return sorted_store[:size]
