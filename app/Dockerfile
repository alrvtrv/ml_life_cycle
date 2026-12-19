FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py .

ENV MODEL_PATH=/app/rf_model.joblib
ENV FEATURES_PATH=/app/rf_features.json
ENV MODEL_VERSION=dev

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]