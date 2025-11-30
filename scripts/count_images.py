# scripts/count_images.py
import os

DATASET_PATH = r"D:\Lego"   # <- change to your path
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

count = 0
for root, _, files in os.walk(DATASET_PATH):
    for f in files:
        if os.path.splitext(f)[1].lower() in EXT:
            count += 1

print("Found", count, "images under", DATASET_PATH)
