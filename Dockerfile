# Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Pour main.py
COPY main.py .
COPY tf-serving.py .
COPY models ./models

RUN pip install fastapi uvicorn tensorflow pillow numpy requests --no-cache-dir

# Port FastAPI
EXPOSE 8000
# Port TF Serving
EXPOSE 8501

# Lancer les deux services en parallèle
CMD tensorflow_model_server --rest_api_port=8501 --model_name=potatoes_model --model_base_path=/app/models/potatoes_model & \
    uvicorn tf-serving:app --host 0.0.0.0 --port 8000