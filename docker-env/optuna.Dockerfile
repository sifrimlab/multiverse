FROM python:3.12-slim

# Optuna as on the host (the study storage schema follows it).
ARG OPTUNA_VERSION=4.8.0
ARG DASHBOARD_VERSION=0.21.0
RUN pip install --no-cache-dir "optuna==${OPTUNA_VERSION}" "optuna-dashboard==${DASHBOARD_VERSION}" && \
    apt-get update && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

COPY docker-env/entrypoint-optuna.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8080
ENTRYPOINT ["/entrypoint.sh"]
