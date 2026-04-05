"""
quick_test.py — Run this BEFORE starting the API to verify everything works.

Usage:
    python quick_test.py                        # uses a synthetic test image
    python quick_test.py path/to/leaf.jpg       # uses your own image
"""

import sys
import numpy as np
from PIL import Image
import tensorflow as tf

MODEL_DIR   = "cropnet-tensorflow2-classifier-cassava-disease-v1-v1"
IMG_SIZE    = 224

# CropNet outputs 6 classes (5 diseases + 1 background/unknown)
CLASS_NAMES = [
    "Cassava Bacterial Blight (CBB)",
    "Cassava Brown Streak Disease (CBSD)",
    "Cassava Green Mottle (CGM)",
    "Cassava Mosaic Disease (CMD)",
    "Healthy",
    "Unknown / Background",
]
NUM_CLASSES = len(CLASS_NAMES)  # 6

print(f"TensorFlow version : {tf.__version__}")
print(f"GPU available      : {bool(tf.config.list_physical_devices('GPU'))}")
print(f"Loading model from : {MODEL_DIR}\n")

# Load
model = tf.saved_model.load(MODEL_DIR)
sigs  = list(model.signatures.keys())
print(f"Signatures found   : {sigs if sigs else 'none — using direct callable'}")

# ── Find the right callable ──
if "serving_default" in sigs:
    _fn     = model.signatures["serving_default"]
    in_key  = list(_fn.structured_input_signature[1].keys())[0]
    out_key = list(_fn.structured_outputs.keys())[0]
    print(f"Using             : serving_default signature")
    print(f"Input key         : {in_key}  |  Output key: {out_key}\n")
    def infer(tensor):
        return _fn(**{in_key: tensor})[out_key].numpy().squeeze()
elif sigs:
    _fn     = model.signatures[sigs[0]]
    in_key  = list(_fn.structured_input_signature[1].keys())[0]
    out_key = list(_fn.structured_outputs.keys())[0]
    print(f"Using             : signature '{sigs[0]}'\n")
    def infer(tensor):
        return _fn(**{in_key: tensor})[out_key].numpy().squeeze()
else:
    print(f"Using             : direct model callable with training=False\n")
    def infer(tensor):
        out = model(tensor, training=False)
        if isinstance(out, dict):
            return out[list(out.keys())[0]].numpy().squeeze()
        elif isinstance(out, (list, tuple)):
            return out[0].numpy().squeeze()
        else:
            return out.numpy().squeeze()

# ── Build test image ──
if len(sys.argv) > 1:
    img = Image.open(sys.argv[1]).convert("RGB")
    print(f"Image loaded      : {sys.argv[1]}  ({img.size})")
else:
    arr = np.random.randint(30, 120, (224, 224, 3), dtype=np.uint8)
    arr[:, :, 1] = np.random.randint(80, 200, (224, 224), dtype=np.uint8)
    img = Image.fromarray(arr)
    print("Image             : synthetic test image (no file provided)")

img    = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
arr    = np.array(img, dtype=np.float32) / 255.0
tensor = tf.constant(arr[np.newaxis])   # [1, 224, 224, 3]

# ── Inference ──
import time
t0    = time.perf_counter()
probs = infer(tensor)
ms    = (time.perf_counter() - t0) * 1000

print(f"\nRaw output shape  : {probs.shape}")
print(f"Raw output values : {probs}")
print(f"Inference time    : {ms:.1f} ms\n")

# Pad or trim to NUM_CLASSES if model output size differs
if len(probs) != NUM_CLASSES:
    print(f"⚠️  Model output {len(probs)} values, expected {NUM_CLASSES}. Adjusting CLASS_NAMES...")
    CLASS_NAMES_USE = CLASS_NAMES[:len(probs)] if len(probs) < NUM_CLASSES else \
                      CLASS_NAMES + [f"Class_{i}" for i in range(NUM_CLASSES, len(probs))]
else:
    CLASS_NAMES_USE = CLASS_NAMES

# Apply softmax if model returned logits
if probs.max() > 1.01 or probs.min() < -0.01:
    exp   = np.exp(probs - probs.max())
    probs = exp / exp.sum()
    print("(Applied softmax — model returned logits)\n")
else:
    # Already probabilities — renormalise just in case
    probs = probs / probs.sum()

print("── Probabilities ──────────────────────────────────────────")
for cls, p in sorted(zip(CLASS_NAMES_USE, probs), key=lambda x: -x[1]):
    bar = "█" * int(p * 30)
    print(f"  {cls:<42} {p*100:6.4f}%  {bar}")

pred = CLASS_NAMES_USE[int(np.argmax(probs))]
print(f"\n✅  Prediction : {pred}  ({max(probs)*100:.4f}%)")
print("\nModel is working. Now run:\n")
print("    uvicorn app:app --host 0.0.0.0 --port 8000 --reload\n")
