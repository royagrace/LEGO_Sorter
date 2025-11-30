## LEGO Sorter CLIP Baseline

This repository provides a minimal yet practical baseline for Lego piece recognition using OpenAI CLIP. It focuses on patch-level text/image similarity heatmaps to detect and label individual parts, and includes a folder-level evaluation utility.

### Features
- `classify_lego_image`: Loads an image, compares ViT patch embeddings with user prompts (e.g., “red 2x4 brick”), generates heatmaps, and returns the predicted label, confidence, binary mask, and overlay-friendly heatmap. Automatically rejects low-confidence or multi-component detections.
- `evaluate_folder`: Runs the classifier over every image in a directory and writes a CSV summary with filename → prediction → confidence → accepted/rejected.
- JIT-disabled CLIP loading for compatibility with CPU/CUDA, plus OpenCV-based connected component analysis for robust single-object enforcement.

### Setup
1. Create/activate a Python environment (3.9+ recommended).
2. Install dependencies:
   ```
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
   pip install git+https://github.com/openai/CLIP.git opencv-python pillow numpy
   ```

### Usage
**Single image classification**
```
python scripts\lego_classifier.py path/to/lego.jpg \
  --prompts "red 2x4 brick" "blue plate" "minifigure torso" "background" \
  --threshold 0.3 \
  --output-mask mask.png \
  --output-overlay overlay.png
```
This prints the structured result and saves the mask plus overlay visualization.

**Project layout**

lego_sorter/
│
├── clip-env/        # (existing) your Miniconda environment folder (not tracked)
├── data/            # your LEGO images
├── scripts/         # your Python scripts
│   └── verify_install.py
├── models/          # optionally save any fine-tuned models here
└── README.md

Quick start

1. Ensure Miniconda is installed and available. If `conda` is not recognized, run `conda init powershell` and re-open PowerShell (or use the full conda.exe path).

2. Create and activate the environment, then install packages (PowerShell):

```powershell
conda create -n clip-env python=3.10 -y
conda activate clip-env
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install git+https://github.com/openai/CLIP.git
python -m pip install opencv-python numpy pillow matplotlib
```

Alternative (conda-forge / conda installs for binaries):

```powershell
conda create -n clip-env python=3.10 -y
conda activate clip-env
conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
conda install -c conda-forge opencv numpy pillow matplotlib -y
python -m pip install git+https://github.com/openai/CLIP.git
```

3. Verify the installation (from the project root):

```powershell
conda activate clip-env
python scripts\verify_install.py
```

Expected output example:

```
PyTorch: <version>
CLIP loaded successfully
OpenCV: <version>
Pillow: <version>
NumPy: <version>
```

Notes

- Put your LEGO images under `data/`.
- Keep any trained models or downloaded weights under `models/`.
- If you want, I can move other Python scripts into `scripts/` and update references. Tell me which files to move next.

