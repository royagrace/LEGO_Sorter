import json
import torch
import clip
from PIL import Image
from tqdm import tqdm

INDEX_FILE = "models/dataset_index.json"
OUTPUT_FILE = "models/embeddings.pt"
EXTRACT_PATCH_EMBEDDINGS = False

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device, jit=False)


def load_index():
    with open(INDEX_FILE, "r") as f:
        return json.load(f)


def get_embedding(img_path):
    img = Image.open(img_path).convert("RGB")
    image_tensor = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        emb = model.encode_image(image_tensor)
    return emb.squeeze().cpu()


def main():
    dataset = load_index()

    embeddings = []
    labels = []
    paths = []

    for entry in tqdm(dataset, desc="Extracting embeddings"):
        try:
            emb = get_embedding(entry["image_path"])
            embeddings.append(emb)
            labels.append(entry["class_id"])
            paths.append(entry["image_path"])
        except Exception as e:
            print(f"Error on {entry['image_path']} → {e}")

    embeddings = torch.stack(embeddings)

    torch.save({
        "embeddings": embeddings,
        "labels": labels,
        "image_paths": paths
    }, OUTPUT_FILE)

    print("Done!")
    print("Saved:", OUTPUT_FILE)
    print("Embedding shape:", embeddings.shape)


if __name__ == "__main__":
    main()
