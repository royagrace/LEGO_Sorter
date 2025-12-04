import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
import clip

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")


def load_reference_embeddings(
    emb_path: Path,
) -> Tuple[torch.Tensor, List[str], List[str]]:
    data = torch.load(emb_path, map_location="cpu")
    embeddings: torch.Tensor = data["embeddings"]  # [N, D]
    labels: List[str] = list(data["labels"])       # [N]
    image_paths: List[str] = list(data["image_paths"])  # [N]
    return embeddings, labels, image_paths


def load_category_metadata(
    csv_path: Path,
) -> Dict[str, Dict[str, str]]:
    """
    Load part_id -> {bigcat, subcat} mapping from CSV.
    Expected columns: ID, bigcat, subcat (and others).
    """
    meta: Dict[str, Dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            part_id = row.get("ID", "").strip()
            if not part_id:
                continue
            meta[part_id] = {
                "bigcat": row.get("bigcat", ""),
                "subcat": row.get("subcat", ""),
            }
    return meta


def load_hierarchical_prototypes(
    proto_path: Path,
) -> Tuple[
    Optional[Tuple[torch.Tensor, List[str]]],
    Optional[Tuple[torch.Tensor, List[str]]],
    Optional[Tuple[torch.Tensor, List[str]]],
]:
    """
    Load prebuilt hierarchical prototypes from .pt file.
    Returns (part_centroids, subcat_centroids, bigcat_centroids).
    """
    data = torch.load(proto_path, map_location="cpu")
    part_data = data.get("part_centroids")
    part_centroids = None
    if part_data and part_data["embeddings"] is not None:
        part_centroids = (
            part_data["embeddings"],
            part_data["labels"],
        )

    sub_data = data.get("subcat_centroids")
    sub_centroids = None
    if sub_data and sub_data["embeddings"] is not None:
        sub_centroids = (
            sub_data["embeddings"],
            sub_data["labels"],
        )

    big_data = data.get("bigcat_centroids")
    big_centroids = None
    if big_data and big_data["embeddings"] is not None:
        big_centroids = (
            big_data["embeddings"],
            big_data["labels"],
        )

    return part_centroids, sub_centroids, big_centroids


def list_images(folder: Path) -> List[Path]:
    imgs: List[Path] = []
    for ext in IMAGE_EXTENSIONS:
        imgs.extend(folder.rglob(f"*{ext}"))
    # Filter out macOS metadata files (._*) and other hidden files
    imgs = [p for p in imgs if not p.name.startswith("._")]
    return sorted(imgs)


def compute_image_embedding(
    img_path: Path,
    model,
    preprocess,
    device: str,
    num_crops: int = 1,
) -> torch.Tensor:
    """
    Compute image embedding with optional multi-crop averaging.
    """
    img = Image.open(img_path).convert("RGB")

    if num_crops == 1:
        # Single center crop (default)
        image_tensor = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = model.encode_image(image_tensor)
        return emb.squeeze().cpu()

    # Multi-crop: center + corners
    w, h = img.size
    crops = [preprocess(img)]  # Center crop

    if num_crops > 1:
        crop_size = min(w, h)
        step = max(1, (max(w, h) - crop_size) // 2)
        for dx, dy in [(0, 0), (step, 0), (0, step), (step, step)]:
            if len(crops) >= num_crops:
                break
            try:
                cropped = img.crop((dx, dy, dx + crop_size, dy + crop_size))
                crops.append(preprocess(cropped))
            except Exception:
                continue

    crop_tensors = torch.stack(crops).to(device)
    with torch.no_grad():
        embs = model.encode_image(crop_tensors)

    avg_emb = embs.mean(dim=0)
    return avg_emb.cpu()  # [D]


def predict_labels(
    target_images: List[Path],
    model_name: str = "ViT-B/32",
    batch_size: int = 1,
    category_meta: Optional[Dict[str, Dict[str, str]]] = None,
    part_centroids: Optional[Tuple[torch.Tensor, List[str]]] = None,
    subcat_centroids: Optional[Tuple[torch.Tensor, List[str]]] = None,
    bigcat_centroids: Optional[Tuple[torch.Tensor, List[str]]] = None,
    part_threshold: float = 0.35,
    subcat_threshold: float = 0.30,
    num_crops: int = 1,
) -> List[Dict[str, str]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(model_name, device=device, jit=False)

    results: List[Dict[str, str]] = []
    for img_path in target_images:
        emb = compute_image_embedding(
            img_path,
            model,
            preprocess,
            device,
            num_crops=num_crops,
        )  # [D]
        emb = torch.nn.functional.normalize(emb.unsqueeze(0), dim=1)  # [1, D]

        result_entry: Dict[str, str] = {"image": str(img_path)}

        # 1) Part-level nearest centroid, if available
        decided = False
        if part_centroids is not None:
            part_mat, part_labels = part_centroids  # [P, D], [P]
            part_mat = part_mat.float()  # Ensure float32
            sims_part = emb @ part_mat.T  # [1, P]
            p_idx = int(torch.argmax(sims_part, dim=1).item())
            p_conf = float(sims_part[0, p_idx].item())
            if p_conf >= part_threshold:
                pred_part = part_labels[p_idx]
                result_entry.update(
                    {
                        "predicted_label": pred_part,
                        "confidence": f"{p_conf:.4f}",
                        "hierarchical_level": "part",
                    }
                )
                if category_meta and pred_part in category_meta:
                    result_entry["big_category"] = category_meta[pred_part][
                        "bigcat"
                    ]
                    result_entry["sub_category"] = category_meta[pred_part][
                        "subcat"
                    ]
                results.append(result_entry)
                decided = True

        if decided:
            continue

        # 2) Subcategory-level fallback
        if subcat_centroids is not None:
            sub_mat, sub_labels = subcat_centroids  # [S, D], [S]
            sub_mat = sub_mat.float()  # Ensure float32
            sims_sub = emb @ sub_mat.T  # [1, S]
            s_idx = int(torch.argmax(sims_sub, dim=1).item())
            s_conf = float(sims_sub[0, s_idx].item())
            if s_conf >= subcat_threshold:
                pred_sub = sub_labels[s_idx]
                result_entry.update(
                    {
                        "predicted_label": "",  # no part-level id
                        "confidence": f"{s_conf:.4f}",
                        "hierarchical_level": "sub_category",
                        "sub_category": pred_sub,
                    }
                )
                # Try to add big category by lookup (any part with same subcat)
                if category_meta is not None:
                    # Find any mapping where subcat matches to infer bigcat
                    # (simple linear scan; OK for moderate sizes)
                    for pid, meta in category_meta.items():
                        if meta.get("subcat") == pred_sub:
                            result_entry["big_category"] = meta.get(
                                "bigcat", ""
                            )
                            break
                results.append(result_entry)
                continue

        # 3) Big-category fallback
        if bigcat_centroids is not None:
            big_mat, big_labels = bigcat_centroids  # [B, D], [B]
            big_mat = big_mat.float()  # Ensure float32
            sims_big = emb @ big_mat.T  # [1, B]
            b_idx = int(torch.argmax(sims_big, dim=1).item())
            b_conf = float(sims_big[0, b_idx].item())
            pred_big = big_labels[b_idx]
            result_entry.update(
                {
                    "predicted_label": "",
                    "confidence": f"{b_conf:.4f}",
                    "hierarchical_level": "big_category",
                    "big_category": pred_big,
                }
            )
            results.append(result_entry)
            continue

        # 4) If no centroids provided, return minimal info
        result_entry.update(
            {
                "predicted_label": "",
                "confidence": f"{0.0:.4f}",
                "hierarchical_level": "unknown",
            }
        )
        results.append(result_entry)

    return results


def _main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Predict classes for new Lego images using precomputed "
            "CLIP embeddings (nearest neighbor)."
        )
    )
    parser.add_argument(
        "folder",
        type=str,
        help="Folder of new Lego images to classify.",
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        default=str(Path("models") / "embeddings.pt"),
        help=(
            "Path to precomputed embeddings.pt (with 'embeddings', "
            "'labels', 'image_paths')."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default="predictions.json",
        help="Path to write JSON predictions.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ViT-B/32",
        help="CLIP model variant (default ViT-B/32).",
    )
    parser.add_argument(
        "--use-hierarchy",
        action="store_true",
        help=(
            "Use hierarchical prototypes (part → subcategory → big category) "
            "with confidence thresholds and fallbacks."
        ),
    )
    parser.add_argument(
        "--prototypes",
        type=str,
        default=None,
        help=(
            "Path to prebuilt hierarchical_prototypes.pt. "
            "If provided with --use-hierarchy, loads centroids from file "
            "instead of computing on the fly."
        ),
    )
    parser.add_argument(
        "--part-threshold",
        type=float,
        default=0.35,
        help="Cosine similarity threshold for part-level acceptance.",
    )
    parser.add_argument(
        "--subcat-threshold",
        type=float,
        default=0.30,
        help="Cosine similarity threshold for subcategory acceptance.",
    )
    parser.add_argument(
        "--labels-csv",
        type=str,
        default=None,
        help=(
            "Optional CSV with part metadata (ID, bigcat, subcat). "
            "If provided, adds big_category and sub_category to output."
        ),
    )
    parser.add_argument(
        "--multi-crop",
        type=int,
        default=1,
        help=(
            "Number of crops to average for prediction (1=single, "
            "5=center+corners for robustness)."
        ),
    )
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.exists():
        raise FileNotFoundError(f"Folder '{folder}' does not exist.")

    emb_path = Path(args.embeddings)
    if not emb_path.exists():
        raise FileNotFoundError(f"Embeddings file '{emb_path}' not found.")

    ref_embeddings, ref_labels, _ = load_reference_embeddings(emb_path)
    images = list_images(folder)
    if not images:
        exts = ", ".join(IMAGE_EXTENSIONS)
        raise ValueError(
            f"No images found in '{folder}' with extensions {exts}."
        )

    # Load category metadata if CSV provided
    category_meta = None
    if args.labels_csv:
        csv_path = Path(args.labels_csv)
        if csv_path.exists():
            category_meta = load_category_metadata(csv_path)
            print(f"Loaded category metadata for {len(category_meta)} parts.")
        else:
            print(f"Warning: --labels-csv '{csv_path}' not found. Skipping.")

    # Build hierarchical centroids if requested
    part_centroids = None
    subcat_centroids = None
    bigcat_centroids = None
    if args.use_hierarchy:
        # Try loading from prebuilt file first
        if args.prototypes:
            proto_path = Path(args.prototypes)
            if proto_path.exists():
                part_centroids, subcat_centroids, bigcat_centroids = (
                    load_hierarchical_prototypes(proto_path)
                )
                print(f"Loaded hierarchical prototypes from {proto_path}")
            else:
                print(
                    f"Warning: --prototypes '{proto_path}' not found. "
                    "Computing centroids on the fly."
                )

        # Fallback: compute on the fly if not loaded
        if part_centroids is None:
            # Part centroids
            grouped: Dict[str, List[torch.Tensor]] = defaultdict(list)
            for emb, pid in zip(ref_embeddings, ref_labels):
                grouped[str(pid)].append(emb)
            part_labels_sorted = sorted(grouped.keys())
            part_mat = []
            for pid in part_labels_sorted:
                stack = torch.stack(grouped[pid], dim=0)
                centroid = stack.mean(dim=0)
                part_mat.append(centroid)
            part_mat_t = torch.stack(part_mat, dim=0)
            part_mat_t = torch.nn.functional.normalize(part_mat_t, dim=1)
            part_centroids = (part_mat_t, part_labels_sorted)

            # Subcategory / Bigcategory centroids require metadata
            if category_meta is not None:
                # Build mapping pid->(bigcat, subcat)
                # Group embeddings by subcat and bigcat
                sub_groups: Dict[str, List[torch.Tensor]] = defaultdict(list)
                big_groups: Dict[str, List[torch.Tensor]] = defaultdict(list)
                for emb, pid in zip(ref_embeddings, ref_labels):
                    meta = category_meta.get(str(pid))
                    if not meta:
                        continue
                    sc = meta.get("subcat", "").strip()
                    bc = meta.get("bigcat", "").strip()
                    if sc:
                        sub_groups[sc].append(emb)
                    if bc:
                        big_groups[bc].append(emb)

                if sub_groups:
                    sub_labels_sorted = sorted(sub_groups.keys())
                    sub_mat = []
                    for sc in sub_labels_sorted:
                        stack = torch.stack(sub_groups[sc], dim=0)
                        sub_mat.append(stack.mean(dim=0))
                    sub_mat_t = torch.stack(sub_mat, dim=0)
                    sub_mat_t = torch.nn.functional.normalize(sub_mat_t, dim=1)
                    subcat_centroids = (sub_mat_t, sub_labels_sorted)

                if big_groups:
                    big_labels_sorted = sorted(big_groups.keys())
                    big_mat = []
                    for bc in big_labels_sorted:
                        stack = torch.stack(big_groups[bc], dim=0)
                        big_mat.append(stack.mean(dim=0))
                    big_mat_t = torch.stack(big_mat, dim=0)
                    big_mat_t = torch.nn.functional.normalize(big_mat_t, dim=1)
                    bigcat_centroids = (big_mat_t, big_labels_sorted)

    preds = predict_labels(
        images,
        model_name=args.model,
        category_meta=category_meta,
        part_centroids=part_centroids,
        subcat_centroids=subcat_centroids,
        bigcat_centroids=bigcat_centroids,
        part_threshold=args.part_threshold,
        subcat_threshold=args.subcat_threshold,
        num_crops=args.multi_crop,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(preds, f, indent=2)

    print(f"Wrote predictions to {out_path}")


if __name__ == "__main__":
    _main()
