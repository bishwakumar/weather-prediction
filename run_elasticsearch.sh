#!/usr/bin/env bash
# Run Elasticsearch so the app can store data at http://localhost:9200
# Requires Docker: https://www.docker.com/products/docker-desktop/

set -e
IMAGE="docker.elastic.co/elasticsearch/elasticsearch:8.11.0"
CONTAINER_NAME="weather-ai-elasticsearch"
PORT=9200

if ! command -v docker &>/dev/null; then
  echo "Docker is not installed or not in PATH."
  echo "Install Docker Desktop: https://www.docker.com/products/docker-desktop/"
  echo "Then run this script again."
  exit 1
fi

docker rm -f "$CONTAINER_NAME" 2>/dev/null || true

echo "Starting Elasticsearch on http://localhost:$PORT ..."
docker run -d \
  --name "$CONTAINER_NAME" \
  -p 9200:9200 \
  -p 9300:9300 \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  -e "ES_JAVA_OPTS=-Xms512m -Xmx512m" \
  "$IMAGE"

echo "Waiting for Elasticsearch to be ready..."
for i in {1..30}; do
  if curl -s -o /dev/null -w "%{http_code}" http://localhost:9200 2>/dev/null | grep -q 200; then
    echo ""
    echo "Elasticsearch is running at http://localhost:9200"
    echo "Start your app with: source .venv/bin/activate && python app.py"
    echo "Data will be stored in Elasticsearch."
    exit 0
  fi
  sleep 2
done

echo "Elasticsearch may still be starting. Check: curl http://localhost:9200"
exit 0
