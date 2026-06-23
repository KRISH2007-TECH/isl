import os
import glob
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LANDMARK_DIR = os.path.join(BASE_DIR, "dataset", "landmarks")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# gather files
labels = sorted([d for d in os.listdir(LANDMARK_DIR) if os.path.isdir(os.path.join(LANDMARK_DIR, d))]) if os.path.exists(LANDMARK_DIR) else []
if not labels:
    print("No landmark data found under", LANDMARK_DIR)
    print("Collect landmark samples by running `scripts/webcam_inference.py` and pressing 'c'.")
    raise SystemExit(0)

X = []
Y = []
for idx, label in enumerate(labels):
    files = glob.glob(os.path.join(LANDMARK_DIR, label, "*.npy"))
    for f in files:
        try:
            arr = np.load(f)
            # expect shape (42,) => 21 landmarks * 2 coords
            if arr.size == 42:
                X.append(arr.flatten())
                Y.append(idx)
        except Exception as e:
            print("Failed to load", f, e)

if len(X) == 0:
    print("No valid landmark .npy files found. Need samples saved via webcam capture.")
    raise SystemExit(0)

X = np.vstack(X)
Y = np.array(Y)

# simple train-test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)

print("Classes:", labels)
print("Samples:", X.shape[0])

clf = LogisticRegression(max_iter=2000)
clf.fit(X_train, y_train)

pred = clf.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred, target_names=labels))

model_path = os.path.join(MODEL_DIR, "landmark_model.joblib")
joblib.dump(clf, model_path)
print("Saved landmark model to", model_path)
