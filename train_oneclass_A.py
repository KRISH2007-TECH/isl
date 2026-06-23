import os
import random
from PIL import Image
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Config
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
TARGET_CLASS = "A"
IMAGE_SIZE = (224, 224)
MAX_TRAIN = 500
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

os.makedirs(MODEL_DIR, exist_ok=True)

# Helper to load images for a given split and classes
def load_images_for_classes(split, classes, max_per_class=None):
    X = []
    y = []
    split_dir = os.path.join(PROCESSED_DIR, split)
    if not os.path.isdir(split_dir):
        return np.zeros((0, IMAGE_SIZE[0]*IMAGE_SIZE[1]*3)), np.array([])
    for idx, cls in enumerate(classes):
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        imgs = [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        random.shuffle(imgs)
        if max_per_class:
            imgs = imgs[:max_per_class]
        for fname in imgs:
            path = os.path.join(cls_dir, fname)
            try:
                img = Image.open(path).convert("RGB").resize(IMAGE_SIZE)
                arr = np.array(img).astype(np.float32) / 255.0
                X.append(arr.flatten())
                y.append(cls)
            except Exception as e:
                print("Error loading", path, e)
    if len(X) == 0:
        return np.zeros((0, IMAGE_SIZE[0]*IMAGE_SIZE[1]*3)), np.array([])
    return np.vstack(X), np.array(y)

# Load training data (only TARGET_CLASS from train)
X_train, y_train = load_images_for_classes("train", [TARGET_CLASS], max_per_class=MAX_TRAIN)
print("Train samples for class A:", X_train.shape[0])
if X_train.shape[0] == 0:
    print("No training images for class A found. Make sure processed/train/A exists.")
    raise SystemExit(1)

# Train IsolationForest as one-class model
clf = IsolationForest(contamination=0.01, random_state=RANDOM_SEED)
clf.fit(X_train)

# Evaluate: load val/test containing all classes and label A as inlier(1) others as outlier(-1)
classes_all = sorted([d for d in os.listdir(os.path.join(PROCESSED_DIR, "test")) if os.path.isdir(os.path.join(PROCESSED_DIR, "test", d))])
print("Detected classes:", classes_all)
X_val, y_val = load_images_for_classes("val", classes_all, max_per_class=200)
X_test, y_test = load_images_for_classes("test", classes_all, max_per_class=200)

def eval_set(X, y, name):
    if X.shape[0] == 0:
        print(f"No {name} data")
        return
    preds = clf.predict(X)  # 1 inlier, -1 outlier
    # convert to binary: 1 -> A, -1 -> not-A
    y_true = np.array([1 if label==TARGET_CLASS else 0 for label in y])
    y_pred = np.array([1 if p==1 else 0 for p in preds])
    acc = accuracy_score(y_true, y_pred)
    print(f"{name} Accuracy (A inlier): {acc:.4f}")
    print(classification_report(y_true, y_pred, target_names=["not_A","A"]))

eval_set(X_val, y_val, "Val")
eval_set(X_test, y_test, "Test")

# Save model
model_path = os.path.join(MODEL_DIR, f"oneclass_{TARGET_CLASS}.joblib")
joblib.dump(clf, model_path)
print("Saved one-class model to", model_path)
