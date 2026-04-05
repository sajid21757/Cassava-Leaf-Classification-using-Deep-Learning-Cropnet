"""
Cassava Leaf Disease Classifier — FastAPI (CropNet MobileNetV3 TF2 SavedModel)
Run: uvicorn app:app --host 127.0.0.1 --port 8000 --reload
Then open: http://127.0.0.1:8000
"""

import io, os, time, logging
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image
import tensorflow as tf

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")

MODEL_DIR = Path(os.getenv("MODEL_DIR", "cropnet-tensorflow2-classifier-cassava-disease-v1-v1"))
IMG_SIZE  = 224

CLASS_NAMES = [
    "Cassava Bacterial Blight (CBB)",
    "Cassava Brown Streak Disease (CBSD)",
    "Cassava Green Mottle (CGM)",
    "Cassava Mosaic Disease (CMD)",
    "Healthy",
    "Unknown / Background",
]
NUM_CLASSES = len(CLASS_NAMES)

DISEASE_INFO = {
    "Cassava Bacterial Blight (CBB)": {
        "description": "Caused by Xanthomonas axonopodis. Produces angular, water-soaked lesions on leaves and causes stem dieback in severe cases.",
        "severity": "High", "color": "#f87171",
        "treatment": "Remove infected material. Apply copper-based bactericide. Use certified disease-free cuttings.",
    },
    "Cassava Brown Streak Disease (CBSD)": {
        "description": "Caused by Cassava brown streak ipomoviruses. Yellow-green streaks on leaves and brown necrotic patches inside roots.",
        "severity": "Very High", "color": "#fb923c",
        "treatment": "Plant certified CBSD-free cuttings. Control whitefly vectors. Use tolerant varieties.",
    },
    "Cassava Green Mottle (CGM)": {
        "description": "Caused by Cassava green mottle virus. Green mottling and mild distortion of young leaves.",
        "severity": "Medium", "color": "#fbbf24",
        "treatment": "Use resistant varieties. Remove heavily infected plants. Control mealybug vectors.",
    },
    "Cassava Mosaic Disease (CMD)": {
        "description": "Most widespread cassava disease globally. Mosaic/chlorotic leaf pattern causing severe yield loss.",
        "severity": "High", "color": "#c084fc",
        "treatment": "Plant CMD-resistant varieties. Rogue infected plants. Control whitefly vectors.",
    },
    "Healthy": {
        "description": "No disease detected. The leaf appears healthy with normal colour, shape, and surface texture.",
        "severity": "None", "color": "#4ade80",
        "treatment": "Continue regular agronomic practices. Monitor regularly for early disease signs.",
    },
    "Unknown / Background": {
        "description": "The image does not clearly match any known cassava disease pattern.",
        "severity": "Unknown", "color": "#94a3b8",
        "treatment": "Please retake the photo with a clear, close-up view of the cassava leaf.",
    },
}

# ── Load model ──
def load_model():
    if not MODEL_DIR.exists():
        raise RuntimeError(f"Model folder '{MODEL_DIR}' not found next to app.py")
    logger.info(f"Loading CropNet from {MODEL_DIR} ...")
    model = tf.saved_model.load(str(MODEL_DIR))
    sigs  = list(model.signatures.keys())
    logger.info(f"Signatures: {sigs if sigs else 'none — using direct callable with training=False'}")

    if "serving_default" in sigs:
        _fn     = model.signatures["serving_default"]
        in_key  = list(_fn.structured_input_signature[1].keys())[0]
        out_key = list(_fn.structured_outputs.keys())[0]
        logger.info(f"Using serving_default  in={in_key}  out={out_key}")
        def infer(tensor):
            return _fn(**{in_key: tensor})[out_key].numpy().squeeze()
    elif sigs:
        _fn     = model.signatures[sigs[0]]
        in_key  = list(_fn.structured_input_signature[1].keys())[0]
        out_key = list(_fn.structured_outputs.keys())[0]
        logger.info(f"Using signature '{sigs[0]}'  in={in_key}  out={out_key}")
        def infer(tensor):
            return _fn(**{in_key: tensor})[out_key].numpy().squeeze()
    else:
        logger.info("No signatures — using direct callable with training=False")
        def infer(tensor):
            out = model(tensor, training=False)
            if isinstance(out, dict):
                return out[list(out.keys())[0]].numpy().squeeze()
            elif isinstance(out, (list, tuple)):
                return out[0].numpy().squeeze()
            else:
                return out.numpy().squeeze()

    return infer

INFER = load_model()

# Warm-up
_dummy = tf.constant(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32))
INFER(_dummy)
logger.info("✅ Warm-up complete")

# ── Helpers ──
def preprocess(image_bytes: bytes) -> tf.Tensor:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot read image: {e}")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    return tf.constant(arr[np.newaxis])

def run_inference(tensor: tf.Tensor) -> np.ndarray:
    probs = INFER(tensor).astype(float)
    if probs.max() > 1.01 or probs.min() < -0.01:
        exp = np.exp(probs - probs.max())
        probs = exp / exp.sum()
    else:
        probs = probs / probs.sum()
    return probs

# ── FastAPI ──
app = FastAPI(title="Cassava Leaf Disease Classifier (CropNet)", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Serve index.html at root ──
@app.get("/", response_class=FileResponse)
def root():
    index_path = Path("index.html")
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found next to app.py")
    return FileResponse(str(index_path), media_type="text/html")

# ── Schemas ──
class PredictionResult(BaseModel):
    predicted_class: str
    confidence: float
    all_probabilities: dict
    disease_info: dict
    inference_time_ms: float

class HealthResponse(BaseModel):
    status: str
    model: str
    tf_version: str
    num_classes: int
    class_names: List[str]

# ── API Routes ──
@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model="CropNet MobileNetV3",
        tf_version=tf.__version__,
        num_classes=NUM_CLASSES,
        class_names=CLASS_NAMES,
    )

@app.post("/predict", response_model=PredictionResult)
async def predict(file: UploadFile = File(...)):
    if file.content_type not in {"image/jpeg", "image/jpg", "image/png", "image/webp"}:
        raise HTTPException(status_code=422, detail="Only JPEG/PNG/WebP accepted.")
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file.")
    t0     = time.perf_counter()
    tensor = preprocess(image_bytes)
    probs  = run_inference(tensor)
    ms     = (time.perf_counter() - t0) * 1000
    idx    = int(np.argmax(probs))
    cls    = CLASS_NAMES[idx]
    conf   = float(probs[idx])
    logger.info(f"  → {cls} ({conf*100:.4f}%) {ms:.1f}ms")
    return PredictionResult(
        predicted_class=cls,
        confidence=round(conf, 6),
        all_probabilities={CLASS_NAMES[i]: round(float(probs[i]), 6) for i in range(NUM_CLASSES)},
        disease_info=DISEASE_INFO.get(cls, {}),
        inference_time_ms=round(ms, 2),
    )

@app.post("/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Max 10 images per batch.")
    results = []
    for f in files:
        image_bytes = await f.read()
        t0     = time.perf_counter()
        tensor = preprocess(image_bytes)
        probs  = run_inference(tensor)
        ms     = (time.perf_counter() - t0) * 1000
        idx    = int(np.argmax(probs))
        cls    = CLASS_NAMES[idx]
        results.append({
            "filename":          f.filename,
            "predicted_class":   cls,
            "confidence":        round(float(probs[idx]), 6),
            "inference_time_ms": round(ms, 2),
            "color":             DISEASE_INFO.get(cls, {}).get("color", "#aaa"),
        })
    return {"results": results, "count": len(results)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
