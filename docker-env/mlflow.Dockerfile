FROM python:3.12-slim

# The server must be at least the client's version (mlflow-skinny in the host
# env): an older server refuses a store migrated by a newer client.
ARG MLFLOW_VERSION=3.12.0
RUN pip install --no-cache-dir "mlflow==${MLFLOW_VERSION}" && \
    apt-get update && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

COPY docker-env/entrypoint-mlflow.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 5000
ENTRYPOINT ["/entrypoint.sh"]
