import os
from PIL import Image
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Resolve paths relative to script
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
IMAGE_SIZE = (224, 224)

def load_split(split):
    split_dir = os.path.join(PROCESSED_DIR, split)
    X = []
    y = []
    classes = sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])
    for idx, cls in enumerate(classes):
        cls_dir = os.path.join(split_dir, cls)
        for fname in os.listdir(cls_dir):
            if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
                continue
            path = os.path.join(cls_dir, fname)
            try:
                img = Image.open(path).convert("RGB").resize(IMAGE_SIZE)
                arr = np.array(img).astype(np.float32) / 255.0
                X.append(arr.flatten())
                y.append(idx)
            except Exception as e:
                print("Error loading", path, e)
    if len(X) == 0:
        return np.zeros((0, IMAGE_SIZE[0]*IMAGE_SIZE[1]*3)), np.array([]), classes
    return np.vstack(X), np.array(y), classes

os.makedirs(MODEL_DIR, exist_ok=True)

# Load data
X_train, y_train, classes = load_split("train")
X_val, y_val, _ = load_split("val")
X_test, y_test, _ = load_split("test")

print("Classes:", classes)
print("Train/Val/Test sizes:", X_train.shape[0], X_val.shape[0], X_test.shape[0])

if X_train.shape[0] == 0:
    print("No training data found. Exiting.")
    exit(1)

# Train a simple logistic regression
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# Evaluate
for name, X, y in [("Val", X_val, y_val), ("Test", X_test, y_test)]:
    if X.shape[0] == 0:
        print(f"No {name} data; skipping")
        continue
    preds = clf.predict(X)
    acc = accuracy_score(y, preds)
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y, preds, target_names=classes))

# Save model
model_path = os.path.join(MODEL_DIR, "quick_model.joblib")
try:
    joblib.dump(clf, model_path)
    print("Saved model to", model_path)
except Exception as e:
    print("Failed to save model:", e)
