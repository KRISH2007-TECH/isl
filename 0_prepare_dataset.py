import os
from PIL import Image
from sklearn.model_selection import train_test_split

# ----------------------------
# CONFIGURATION
# ----------------------------
# Resolve dataset paths relative to this script file to avoid cwd issues
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(BASE_DIR, "dataset", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")
LABELS_FILE = os.path.join(BASE_DIR, "dataset", "labels.txt")
IMAGE_SIZE = (224, 224)
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# Ensure processed directory exists and create split subfolders
os.makedirs(PROCESSED_DIR, exist_ok=True)
for folder in ["train", "val", "test"]:
    os.makedirs(os.path.join(PROCESSED_DIR, folder), exist_ok=True)

# Verify raw data directory exists
if not os.path.isdir(RAW_DIR):
    raise FileNotFoundError(f"RAW_DIR not found: {RAW_DIR}")

# Get class folders
classes = sorted([d for d in os.listdir(RAW_DIR) if os.path.isdir(os.path.join(RAW_DIR, d))])
print("Classes found:", classes)

# Save class names
with open(LABELS_FILE, "w") as f:
    for label in classes:
        f.write(label + "\n")

# Process images
for label in classes:
    img_dir = os.path.join(RAW_DIR, label)
    images = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    
    # Split into train, val, test
    train_imgs, test_imgs = train_test_split(images, test_size=TEST_SIZE, random_state=42)
    train_imgs, val_imgs = train_test_split(train_imgs, test_size=VAL_SIZE, random_state=42)

    for split_name, split_imgs in [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]:
        save_dir = os.path.join(PROCESSED_DIR, split_name, label)
        os.makedirs(save_dir, exist_ok=True)
        for img_name in split_imgs:
            src_path = os.path.join(img_dir, img_name)
            dst_path = os.path.join(save_dir, img_name)
            try:
                img = Image.open(src_path).convert("RGB")
                img = img.resize(IMAGE_SIZE)
                img.save(dst_path)
            except Exception as e:
                print("Error:", src_path, e)

print("\nDataset preparation complete!")
