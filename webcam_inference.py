import os
import cv2
import numpy as np
from PIL import Image
import joblib

mp = None
mp_solutions = None
try:
    import mediapipe as mp
    mp_solutions = getattr(mp, "solutions", None)
    if mp_solutions is None:
        # some installs expose solutions differently
        from mediapipe import solutions as mp_solutions
        mp = None
except Exception:
    try:
        from mediapipe import solutions as mp_solutions
    except Exception:
        try:
            import mediapipe.python.solutions as mp_solutions
        except Exception:
            mp_solutions = None

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# prefer subset model if available
MODEL_PATH = os.path.join(BASE_DIR, "models", "quick_subset_model.joblib")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, "models", "quick_model.joblib")
LABELS_FILE = os.path.join(BASE_DIR, "dataset", "labels.txt")
IMAGE_SIZE = (224, 224)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

clf = joblib.load(MODEL_PATH)
with open(LABELS_FILE, "r") as f:
    classes = [line.strip() for line in f if line.strip()]

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

mp_hands = mp_solutions.hands if mp_solutions is not None else None
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5) if mp_hands else None
mp_drawing = mp_solutions.drawing_utils if mp_solutions is not None else None

print("Press 'q' to quit")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape

    pred_label = "-"
    landmark_vector = None
    # If MediaPipe available, detect hand and crop ROI
    if hands is not None:
        results = hands.process(frame_rgb)
        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0]
            # draw landmarks
            if mp_drawing:
                mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            # draw numbered landmark points (0-20)
            for idx_pt, p in enumerate(lm.landmark):
                px = int(p.x * w)
                py = int(p.y * h)
                cv2.circle(frame, (px, py), 3, (0, 0, 255), -1)
                cv2.putText(frame, str(idx_pt), (px + 6, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            # compute normalized 21 landmarks (x,y) relative to image size
            xs = [p.x for p in lm.landmark]
            ys = [p.y for p in lm.landmark]
            # landmark coordinates normalized to [0,1] by image width/height
            landmark_vector = []
            for p in lm.landmark:
                landmark_vector.append(p.x)
                landmark_vector.append(p.y)
            # as numpy array
            landmark_vector = np.array(landmark_vector, dtype=np.float32)

            # If a landmark-trained model exists, try predicting from landmarks
            landmark_model_path = os.path.join(BASE_DIR, "models", "landmark_model.joblib")
            if os.path.exists(landmark_model_path):
                try:
                    lm_clf = joblib.load(landmark_model_path)
                    pred = lm_clf.predict(landmark_vector.reshape(1, -1))[0]
                    pred_label = classes[int(pred)] if int(pred) < len(classes) else str(pred)
                except Exception:
                    pred_label = "ERR_lm"
            else:
                # fallback: still attempt image-based prediction on hand bbox
                x_min = int(max(0, min(xs) * w) - 20)
                x_max = int(min(w, max(xs) * w) + 20)
                y_min = int(max(0, min(ys) * h) - 20)
                y_max = int(min(h, max(ys) * h) + 20)
                if x_max - x_min > 10 and y_max - y_min > 10:
                    roi = frame_rgb[y_min:y_max, x_min:x_max]
                    pil = Image.fromarray(roi).resize(IMAGE_SIZE).convert("RGB")
                    arr = np.array(pil).astype(np.float32) / 255.0
                    X = arr.flatten().reshape(1, -1)
                    try:
                        pred = clf.predict(X)[0]
                        pred_label = classes[int(pred)] if int(pred) < len(classes) else str(pred)
                    except Exception:
                        pred_label = f"ERR"
        else:
            pred_label = "No hand"
    else:
        # fallback: predict on center crop
        cy, cx = h // 2, w // 2
        size = min(h, w) // 2
        roi = frame_rgb[cy - size // 2: cy + size // 2, cx - size // 2: cx + size // 2]
        pil = Image.fromarray(roi).resize(IMAGE_SIZE).convert("RGB")
        arr = np.array(pil).astype(np.float32) / 255.0
        X = arr.flatten().reshape(1, -1)
        try:
            pred = clf.predict(X)[0]
            pred_label = classes[int(pred)] if int(pred) < len(classes) else str(pred)
        except Exception:
            pred_label = "ERR"

    # overlay prediction
    cv2.putText(frame, f"Pred: {pred_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.imshow("Webcam Inference", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('c') and landmark_vector is not None:
        # capture current landmark vector; ask label in terminal
        print("Capture pressed. Enter label (or empty to cancel):", end=" ")
        try:
            label = input().strip()
        except Exception:
            label = ""
        if label:
            save_dir = os.path.join(BASE_DIR, "dataset", "landmarks", label)
            os.makedirs(save_dir, exist_ok=True)
            # save with timestamp
            import time
            fname = f"lm_{int(time.time()*1000)}.npy"
            np.save(os.path.join(save_dir, fname), landmark_vector)
            print(f"Saved landmark to {os.path.join(save_dir, fname)}")
    if key == ord('i') and landmark_vector is not None:
        # print the 21 landmark (x,y) coords
        coords = [(float(landmark_vector[i*2]), float(landmark_vector[i*2+1])) for i in range(21)]
        print("Landmark coords:")
        for i, c in enumerate(coords):
            print(f"{i}: {c}")

cap.release()
cv2.destroyAllWindows()
