import os
from PIL import Image
import numpy as np
import joblib

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_PATH = os.path.join(BASE_DIR, "models", "quick_model.joblib")
LABELS_FILE = os.path.join(BASE_DIR, "dataset", "labels.txt")
IMAGE_SIZE = (224, 224)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

clf = joblib.load(MODEL_PATH)

# load labels
with open(LABELS_FILE, "r") as f:
    classes = [line.strip() for line in f if line.strip()]

# iterate test images
test_dir = os.path.join(PROCESSED_DIR, "test")
results = []
for cls in sorted(os.listdir(test_dir)):
    cls_dir = os.path.join(test_dir, cls)
    if not os.path.isdir(cls_dir):
        continue
    for fname in sorted(os.listdir(cls_dir)):
        if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        path = os.path.join(cls_dir, fname)
        try:
            img = Image.open(path).convert("RGB").resize(IMAGE_SIZE)
            arr = np.array(img).astype(np.float32) / 255.0
            X = arr.flatten().reshape(1, -1)
            pred = clf.predict(X)[0]
            pred_label = classes[int(pred)] if int(pred) < len(classes) else str(pred)
            results.append((path, cls, pred_label))
        except Exception as e:
            results.append((path, cls, f"ERROR: {e}"))

# print results
for path, true_label, pred_label in results:
    print(f"{os.path.relpath(path, BASE_DIR)} -> true: {true_label} | pred: {pred_label}")

# summary
correct = sum(1 for _, t, p in results if t == p)
print(f"\n{correct}/{len(results)} correct")
