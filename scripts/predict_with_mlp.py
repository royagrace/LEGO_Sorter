"""
Predict big categories using the trained MLP classifier.

This script uses a trained MLP classifier to predict big categories
for LEGO parts from their CLIP embeddings. It can process a single
image or a folder of images.

Usage:
    # Single image
    python scripts/predict_with_mlp.py --image path/to/image.jpg \
        --model-checkpoint models/mlp_classifier.pt \
        --clip-model ViT-L/14@336px \
        --multi-crop 5

    # Folder of images
    python scripts/predict_with_mlp.py --folder path/to/images \
        --model-checkpoint models/mlp_classifier.pt \
        --clip-model ViT-L/14@336px \
        --multi-crop 5 \
        --output predictions_mlp.json
"""

import argparse
import json
import os
import torch
import torch.nn as nn
import clip
from PIL import Image
from tqdm import tqdm


class MLPClassifier(nn.Module):
    """Multi-Layer Perceptron for category classification."""

    def __init__(self, input_dim=768, hidden_dim1=256, hidden_dim2=128,
                 num_classes=13, dropout=0.3):
        super(MLPClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.fc3 = nn.Linear(hidden_dim2, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)

        x = self.fc3(x)
        return x


def compute_image_embedding(image_path, model, preprocess, device,
                            num_crops=1):
    """Compute CLIP embedding with optional multi-crop averaging."""
    image = Image.open(image_path).convert("RGB")

    if num_crops == 1:
        # Standard center crop
        image_tensor = preprocess(image).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = model.encode_image(image_tensor)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        return embedding.cpu().squeeze(0)
    else:
        # Multi-crop: center + 4 corners
        width, height = image.size
        crop_size = min(width, height)

        crops = []
        # Center crop
        left = (width - crop_size) // 2
        top = (height - crop_size) // 2
        crops.append(image.crop((left, top, left + crop_size,
                                 top + crop_size)))

        # Four corner crops
        # Top-left
        crops.append(image.crop((0, 0, crop_size, crop_size)))
        # Top-right
        crops.append(image.crop((width - crop_size, 0, width,
                                 crop_size)))
        # Bottom-left
        crops.append(image.crop((0, height - crop_size, crop_size,
                                 height)))
        # Bottom-right
        crops.append(image.crop((width - crop_size, height - crop_size,
                                 width, height)))        # Process all crops
        embeddings = []
        for crop in crops:
            crop_tensor = preprocess(crop).unsqueeze(0).to(device)
            with torch.no_grad():
                embedding = model.encode_image(crop_tensor)
                embedding = embedding / embedding.norm(dim=-1, keepdim=True)
            embeddings.append(embedding.cpu())

        # Average embeddings
        avg_embedding = torch.stack(embeddings).mean(dim=0).squeeze(0)
        avg_embedding = avg_embedding / avg_embedding.norm()
        return avg_embedding


def predict_single_image(image_path, mlp_model, clip_model,
                         preprocess, device, idx_to_bigcat,
                         num_crops=1):
    """Predict big category for a single image."""
    # Get CLIP embedding
    embedding = compute_image_embedding(
        image_path, clip_model, preprocess, device, num_crops)

    # Predict with MLP
    mlp_model.eval()
    with torch.no_grad():
        embedding_tensor = embedding.unsqueeze(0).to(device)
        logits = mlp_model(embedding_tensor)
        probs = torch.softmax(logits, dim=1)
        confidence, pred_idx = probs.max(1)

        pred_idx = pred_idx.item()
        confidence = confidence.item()
        predicted_category = idx_to_bigcat[pred_idx]

    return {
        "predicted_category": predicted_category,
        "confidence": float(confidence),
        "class_index": pred_idx
    }


def predict_folder(folder_path, mlp_model, clip_model,
                   preprocess, device, idx_to_bigcat, num_crops=1):
    """Predict big categories for all images in a folder."""
    results = {}

    # Find all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    image_files = []

    for root, _, files in os.walk(folder_path):
        for file in files:
            if os.path.splitext(file.lower())[1] in image_extensions:
                image_files.append(os.path.join(root, file))

    print(f"Found {len(image_files)} images to process")

    # Process each image
    for image_path in tqdm(image_files, desc="Predicting"):
        try:
            prediction = predict_single_image(
                image_path, mlp_model, clip_model, preprocess,
                device, idx_to_bigcat, num_crops
            )
            results[image_path] = prediction
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            results[image_path] = {"error": str(e)}

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Predict big categories using MLP classifier")
    parser.add_argument("--image", type=str,
                        help="Path to a single image to classify")
    parser.add_argument("--folder", type=str,
                        help="Path to folder containing images")
    parser.add_argument("--model-checkpoint", type=str,
                        default="models/mlp_classifier.pt",
                        help="Path to trained MLP model checkpoint")
    parser.add_argument("--clip-model", type=str, default="ViT-B/32",
                        help="CLIP model (ViT-B/32, ViT-L/14@336px)")
    parser.add_argument("--multi-crop", type=int, default=1,
                        help="Crops: 1 for center, 5 for center+corners")
    parser.add_argument("--output", type=str,
                        help="Output JSON (folder mode only)")

    args = parser.parse_args()

    if not args.image and not args.folder:
        parser.error("Must specify either --image or --folder")

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load CLIP model
    print(f"Loading CLIP model: {args.clip_model}")
    clip_model, preprocess = clip.load(args.clip_model, device=device)
    clip_model.eval()

    # Load MLP checkpoint
    print(f"Loading MLP checkpoint: {args.model_checkpoint}")
    checkpoint = torch.load(args.model_checkpoint, map_location=device)

    # Extract metadata
    idx_to_bigcat = checkpoint['idx_to_bigcat']
    input_dim = checkpoint['input_dim']
    hidden_dim1 = checkpoint['hidden_dim1']
    hidden_dim2 = checkpoint['hidden_dim2']
    num_classes = checkpoint['num_classes']
    dropout = checkpoint['dropout']

    val_acc = checkpoint['best_val_acc']
    print(f"Model trained with validation accuracy: {val_acc:.2f}%")
    print(f"Number of categories: {num_classes}")    # Initialize MLP model
    mlp_model = MLPClassifier(
        input_dim=input_dim,
        hidden_dim1=hidden_dim1,
        hidden_dim2=hidden_dim2,
        num_classes=num_classes,
        dropout=dropout
    ).to(device)
    mlp_model.load_state_dict(checkpoint['model_state_dict'])
    mlp_model.eval()

    # Predict
    if args.image:
        # Single image prediction
        print(f"\nProcessing image: {args.image}")
        result = predict_single_image(
            args.image, mlp_model, clip_model, preprocess, device,
            idx_to_bigcat, args.multi_crop
        )

        print("\nPrediction:")
        print(f"  Category: {result['predicted_category']}")
        print(f"  Confidence: {result['confidence']:.4f}")
        print(f"  Class Index: {result['class_index']}")

    else:
        # Folder prediction
        print(f"\nProcessing folder: {args.folder}")
        results = predict_folder(
            args.folder, mlp_model, clip_model, preprocess, device,
            idx_to_bigcat, args.multi_crop
        )

        # Print summary
        successful = sum(1 for r in results.values() if 'error' not in r)
        print(f"\nSuccessfully predicted: {successful}/{len(results)}")

        # Count predictions per category
        category_counts = {}
        for result in results.values():
            if 'predicted_category' in result:
                cat = result['predicted_category']
                category_counts[cat] = category_counts.get(cat, 0) + 1

        print("\nPredictions by category:")
        sorted_cats = sorted(category_counts.items(),
                             key=lambda x: x[1], reverse=True)
        for cat, count in sorted_cats:
            print(f"  {cat}: {count}")

        # Save results if output path specified
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nPredictions saved to: {args.output}")


if __name__ == "__main__":
    main()
