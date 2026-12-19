# Image for the inference service and the dashboard (build context = project root, see docker-compose.yml).
# Keeps the repo layout (/app/inference, /app/training, /app/dashboard, /app/simulation) so paths resolve the
# same way as on Windows. Models, data and reports are mounted as volumes, not copied in.
FROM python:3.12-slim
WORKDIR /app
COPY requirements-local.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-local.txt
COPY training ./training
COPY inference ./inference
COPY dashboard ./dashboard
COPY simulation/config.json ./simulation/config.json
ENV PYTHONUNBUFFERED=1
