import os
from PIL import Image

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(BASE, "dataset", "raw")

classes = ["hello", "thanks"]
NUM_IMAGES = 20
SIZE = (300, 300)

os.makedirs(RAW_DIR, exist_ok=True)
for cls in classes:
    cls_dir = os.path.join(RAW_DIR, cls)
    os.makedirs(cls_dir, exist_ok=True)
    for i in range(NUM_IMAGES):
        r = int(255 * (i / NUM_IMAGES))
        g = int(128)
        b = int(255 * (1 - i / NUM_IMAGES))
        img = Image.new("RGB", SIZE, (r, g, b))
        img_path = os.path.join(cls_dir, f"{cls}_{i}.png")
        img.save(img_path)

print(f"Generated {NUM_IMAGES} images for classes: {classes} in {RAW_DIR}")
