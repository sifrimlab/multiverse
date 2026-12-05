FROM python:3.11-slim
RUN pip install --no-cache-dir "numpy<3" "h5py<4"
COPY run.py /app/run.py
ENTRYPOINT ["python", "/app/run.py"]
