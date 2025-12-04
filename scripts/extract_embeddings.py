import argparse
import json
import torch
import clip
from PIL import Image
from tqdm import tqdm

INDEX_FILE = "dataset_index.json"
OUTPUT_FILE = "embeddings.pt"
EXTRACT_PATCH_EMBEDDINGS = False


def load_index():
    with open(INDEX_FILE, "r") as f:
        return json.load(f)


def get_embedding_multicrop(
    img_path, model, preprocess, device, num_crops=5
):
    """
    Extract embedding with multi-crop averaging for robustness.
    """
    img = Image.open(img_path).convert("RGB")
    w, h = img.size

    # Generate crops: center + 4 corners
    crops = []
    if num_crops >= 1:
        # Center crop (default CLIP preprocessing does this)
        crops.append(preprocess(img))

    if num_crops > 1:
        # 4 corner crops + slight zoom
        crop_size = min(w, h)
        step = max(1, (max(w, h) - crop_size) // 2)

        for dx, dy in [(0, 0), (step, 0), (0, step), (step, step)]:
            if len(crops) >= num_crops:
                break
            try:
                cropped = img.crop(
                    (dx, dy, dx + crop_size, dy + crop_size)
                )
                crops.append(preprocess(cropped))
            except Exception:
                continue

    # Stack and encode
    if not crops:
        crops = [preprocess(img)]

    crop_tensors = torch.stack(crops).to(device)
    with torch.no_grad():
        embs = model.encode_image(crop_tensors)

    # Average embeddings across crops
    avg_emb = embs.mean(dim=0)
    return avg_emb.cpu()


def get_embedding(img_path, model, preprocess, device):
    """Single-crop embedding (legacy)."""
    img = Image.open(img_path).convert("RGB")
    image_tensor = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        emb = model.encode_image(image_tensor)
    return emb.squeeze().cpu()


def main():
    parser = argparse.ArgumentParser(
        description="Extract CLIP embeddings from dataset index."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ViT-L/14@336px",
        help="CLIP model name (default: ViT-L/14@336px for higher res).",
    )
    parser.add_argument(
        "--multi-crop",
        type=int,
        default=5,
        help="Number of crops to average (1=single, 5=center+corners).",
    )
    parser.add_argument(
        "--index",
        type=str,
        default=INDEX_FILE,
        help="Path to dataset index JSON.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=OUTPUT_FILE,
        help="Output path for embeddings.pt file.",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP model: {args.model} on {device}...")
    model, preprocess = clip.load(args.model, device=device, jit=False)
    print(f"Model loaded. Embedding dim: {model.visual.output_dim}")

    with open(args.index, "r") as f:
        dataset = json.load(f)

    embeddings = []
    labels = []
    paths = []

    use_multicrop = args.multi_crop > 1
    desc = (
        f"Extracting embeddings ({args.multi_crop}-crop)"
        if use_multicrop
        else "Extracting embeddings"
    )

    for entry in tqdm(dataset, desc=desc):
        try:
            if use_multicrop:
                emb = get_embedding_multicrop(
                    entry["image_path"],
                    model,
                    preprocess,
                    device,
                    num_crops=args.multi_crop,
                )
            else:
                emb = get_embedding(
                    entry["image_path"], model, preprocess, device
                )
            embeddings.append(emb)
            labels.append(entry["class_id"])
            paths.append(entry["image_path"])
        except Exception as e:
            print(f"Error on {entry['image_path']} → {e}")

    embeddings = torch.stack(embeddings)

    torch.save(
        {"embeddings": embeddings, "labels": labels, "image_paths": paths},
        args.output,
    )

    print("Done!")
    print("Saved:", args.output)
    print("Embedding shape:", embeddings.shape)


if __name__ == "__main__":
    main()
