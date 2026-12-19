FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=0

WORKDIR /app

# System libraries required by OpenCV, MediaPipe, and ONNX/PyTorch CPU execution.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libegl1 \
    libgles2 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download all local models into the image so runtime works 100% offline.
RUN mkdir -p data/models data/incidents data/uploads \
    && python -c "from ultralytics import YOLO; YOLO('data/models/yolov8n.pt'); YOLO('data/models/yolov8s.pt')" \
    && python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', 'data/models/face_landmarker.task')"
RUN python -c "from insightface.app import FaceAnalysis; fa = FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider']); fa.prepare(ctx_id=-1, det_size=(320, 320))"
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2', device='cpu')"
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8')"

COPY data/ ./data/
COPY app/ ./app/

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    YOLO_OFFLINE=true

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
