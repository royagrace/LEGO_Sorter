# LEGO Part Classifier

A LEGO part classification system using OpenAI CLIP embeddings with both zero-shot and supervised learning approaches. Supports hierarchical classification (part → subcategory → big category) and achieves high accuracy using multi-crop inference and high-resolution vision models.

## Features

- **Zero-shot Classification**: Hierarchical nearest-neighbor matching using CLIP embeddings
- **Supervised MLP Classifier**: Multi-layer perceptron trained on embeddings for improved big category prediction
- **Multi-crop Inference**: Averages predictions from center + 4 corner crops for robustness
- **High-Resolution Models**: Support for ViT-L/14@336px (768-dim) for better fine-grained recognition
- **GPU Acceleration**: Embeddings extracted using NVIDIA GPU for faster processing

## Project Structure

```
LEGO_sorter/
├── clip-env/                    # Python virtual environment (not tracked)
├── data/
│   └── lego_part_categories_big.csv    # Part metadata with categories
├── models/
│   ├── embeddings.pt            # Training embeddings (768-dim from ViT-L/14@336px)
│   ├── hierarchical_prototypes.pt      # Centroids for zero-shot classification
│   ├── dataset_index.json       # Training image paths and labels
│   ├── testing_dataset_index.json      # Test set ground truth
│   ├── original_vitb32/         # Baseline ViT-B/32 results
│   └── highres_vitl14/          # High-res ViT-L/14@336px results
├── scripts/
│   ├── extract_embeddings.py    # Extract CLIP embeddings from images
│   ├── build_hierarchical_prototypes.py  # Compute centroids
│   ├── predict_from_embeddings.py        # Zero-shot classification
│   ├── train_mlp_classifier.py  # Train supervised MLP
│   ├── predict_with_mlp.py      # MLP inference
│   ├── evaluate_accuracy.py     # Evaluate zero-shot predictions
│   ├── evaluate_mlp_accuracy.py # Evaluate MLP predictions
│   └── ...
└── README.md
```

## Setup

### Prerequisites
- Python 3.10+
- NVIDIA GPU (recommended for embedding extraction)
  - GPU used in development: NVIDIA Tesla on mill.mst.edu cluster (gpu-15-32 node)

### Installation

1. **Create virtual environment:**
```powershell
python -m venv clip-env
& clip-env\Scripts\Activate.ps1
```

2. **Install dependencies:**
```powershell
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install git+https://github.com/openai/CLIP.git
pip install opencv-python pillow tqdm pandas
```

## Usage

### Option 1: Zero-Shot Classification (No Training Required)

This approach uses nearest-neighbor matching with hierarchical fallback.

**Step 1: Extract embeddings from training images**
```powershell
# NOTE: Update paths in extract_embeddings.py to match your training data location
python scripts\extract_embeddings.py --model ViT-L/14@336px --multi-crop 5
```
> ⚠️ **Path Configuration Required**: Edit `scripts/extract_embeddings.py` and update `INDEX_FILE` to point to your training dataset index. The training images are not included in this repository.

**Step 2: Build hierarchical prototypes**
```powershell
python scripts\build_hierarchical_prototypes.py
```

**Step 3: Run predictions**
```powershell
python scripts\predict_from_embeddings.py "path\to\test\images" --model ViT-L/14@336px --multi-crop 5 --use-hierarchy --prototypes models\hierarchical_prototypes.pt --labels-csv data\lego_part_categories_big.csv --part-threshold 0.45 --output models\predictions.json
```

**Step 4: Evaluate accuracy**
```powershell
python scripts\evaluate_accuracy.py models\testing_dataset_index.json models\predictions.json --labels-csv data\lego_part_categories_big.csv --embeddings models\embeddings.pt --output models\accuracy_report.json
```

### Option 2: Supervised MLP Classification (Higher Accuracy)

This approach trains a neural network on the embeddings for improved category prediction.

**Steps 1-2:** Same as Option 1 (extract embeddings and build prototypes)

**Step 3: Train MLP classifier**
```powershell
python scripts\train_mlp_classifier.py --embeddings models\embeddings.pt --dataset-index models\dataset_index.json --labels-csv data\lego_part_categories_big.csv --output models\mlp_classifier.pt --epochs 30 --batch-size 64 --learning-rate 0.0001
```

**Step 4: Run MLP predictions**
```powershell
python scripts\predict_with_mlp.py --folder "path\to\test\images" --model-checkpoint models\mlp_classifier.pt --clip-model ViT-L/14@336px --multi-crop 5 --output models\predictions_mlp.json
```

**Step 5: Evaluate MLP accuracy**
```powershell
python scripts\evaluate_mlp_accuracy.py --ground-truth models\testing_dataset_index.json --predictions models\predictions_mlp.json --labels-csv data\lego_part_categories_big.csv
```

## Results

### Accuracy Comparison

**Test Set Performance (60 held-out images):**

| Method | Big Category Accuracy | Notes |
|--------|----------------------|-------|
| Zero-shot CLIP (ViT-B/32, single crop) | 36.7% (22/60) | Baseline |
| Supervised MLP (ViT-B/32) | 55.0% (33/60) | +18.3% improvement |
| Zero-shot CLIP (ViT-L/14@336px, 5-crop) | 60.0% (36/60) | Higher resolution + multi-crop |
| **Supervised MLP (ViT-L/14@336px, 5-crop)** | **73.3% (44/60)** | **Best test performance** |

**Training Set Performance (105,451 images with 80/20 split):**
- MLP (ViT-L/14@336px) validation accuracy: **97.89%**
- MLP (ViT-L/14@336px) training accuracy: **97.15%**

### Performance Notes
- **MLP consistently outperforms zero-shot** by significant margins
- Multi-crop averaging (5 crops) improves robustness to pose/framing variations
- ViT-L/14@336px (768-dim) provides better features than ViT-B/32 (512-dim)
- Training set: 105,451 images across 476 unique parts in 13 big categories

## Model Configuration

### Embedding Extraction
- **Model:** ViT-L/14@336px
- **Input resolution:** 336×336 pixels
- **Multi-crop:** Center + 4 corners (5 total)
- **Output dimension:** 768
- **Hardware:** NVIDIA Tesla GPU (16GB VRAM)
- **Processing time:** ~4 hours for 105k images with multi-crop

### MLP Architecture
- **Input:** 768-dimensional CLIP embeddings
- **Hidden layers:** [256, 128] with ReLU activation and Dropout(0.3)
- **Output:** 13 big categories
- **Training:** 30 epochs, learning rate 0.0001, batch size 64
- **Loss:** Cross-entropy

## File Path Notes

The following files require path configuration for your local system:

- **`scripts/extract_embeddings.py`**: Update `INDEX_FILE` to point to your training dataset index (default: `dataset_index.json`)
- **`scripts/build_dataset_index.py`**: Set root directory for your training images
- **Prediction scripts**: Provide test image folder path as command-line argument

**Note:** Training images are not included in this repository due to size. You need to provide your own LEGO part images and create a dataset index with `build_dataset_index.py`.

## Additional Utilities

- **`scripts/crop_foreground.py`**: OpenCV-based foreground extraction for removing backgrounds
- **`scripts/delete_hidden_files.py`**: Clean hidden files from image directories
- **`scripts/fix_paths_for_mill.py`**: Convert Windows paths to Linux for remote execution
- **`scripts/lego_classifier.py`**: Legacy patch-level text/image similarity classifier

## License

This project uses OpenAI CLIP under the MIT License.

