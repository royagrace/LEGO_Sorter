import torch
import clip
import cv2
from PIL import Image
import numpy as np

print("PyTorch:", torch.__version__)
print("CLIP loaded:", "Yes" if clip else "No")
print("OpenCV:", cv2.__version__)
print("Pillow:", Image.__version__)
print("NumPy:", np.__version__)
