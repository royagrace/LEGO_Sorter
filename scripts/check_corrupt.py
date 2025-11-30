# scripts/check_corrupt.py
from PIL import Image
import os

DATASET_PATH = r"D:\Lego"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
bad = []

for root, _, files in os.walk(DATASET_PATH):
    for f in files:
        if os.path.splitext(f)[1].lower() in EXT:
            p = os.path.join(root, f)
            try:
                Image.open(p).verify()
            except Exception as e:
                bad.append((p, str(e)))

print("Corrupt files:", len(bad))
for p, e in bad[:20]:
    print(p, "->", e)
