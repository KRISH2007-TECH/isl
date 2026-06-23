import os
import random
from PIL import Image
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Config
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
IMAGE_SIZE = (224, 224)
N_CLASSES = 10
MAX_PER_CLASS = 200
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

def load_subset(split, classes_subset=None):
    split_dir = os.path.join(PROCESSED_DIR, split)
    if not os.path.isdir(split_dir):
        return np.zeros((0, IMAGE_SIZE[0]*IMAGE_SIZE[1]*3)), np.array([]), []
    all_classes = sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])
    if classes_subset is None:
        classes_subset = all_classes[:N_CLASSES]
    X = []
    y = []
    for idx, cls in enumerate(classes_subset):
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        imgs = [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        random.shuffle(imgs)
        imgs = imgs[:MAX_PER_CLASS]
        for fname in imgs:
            path = os.path.join(cls_dir, fname)
            try:
                img = Image.open(path).convert("RGB").resize(IMAGE_SIZE)
                arr = np.array(img).astype(np.float32) / 255.0
                X.append(arr.flatten())
                y.append(idx)
            except Exception as e:
                print("Error loading", path, e)
    if len(X) == 0:
        return np.zeros((0, IMAGE_SIZE[0]*IMAGE_SIZE[1]*3)), np.array([]), classes_subset
    return np.vstack(X), np.array(y), classes_subset

os.makedirs(MODEL_DIR, exist_ok=True)

print(f"Using up to {N_CLASSES} classes, up to {MAX_PER_CLASS} images per class")

# Determine subset of classes from processed/train
train_dir = os.path.join(PROCESSED_DIR, "train")
available = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
classes_subset = available[:N_CLASSES]
print("Selected classes:", classes_subset)

X_train, y_train, _ = load_subset("train", classes_subset)
X_val, y_val, _ = load_subset("val", classes_subset)
X_test, y_test, _ = load_subset("test", classes_subset)

print("Train/Val/Test sizes:", X_train.shape[0], X_val.shape[0], X_test.shape[0])

if X_train.shape[0] == 0:
    print("No training data found for subset. Exiting.")
    exit(1)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

for name, X, y in [("Val", X_val, y_val), ("Test", X_test, y_test)]:
    if X.shape[0] == 0:
        print(f"No {name} data; skipping")
        continue
    preds = clf.predict(X)
    acc = accuracy_score(y, preds)
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y, preds, target_names=classes_subset))

model_path = os.path.join(MODEL_DIR, "quick_subset_model.joblib")
joblib.dump(clf, model_path)
print("Saved model to", model_path)
