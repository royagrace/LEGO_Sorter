import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set

import torch
import clip
from PIL import Image

# Reuse constants
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")

# We import helper functions from predict_from_embeddings if available.
# Fall back to local copies for robustness.
try:  # pragma: no cover
    from predict_from_embeddings import (  # type: ignore
        load_reference_embeddings,
        load_category_metadata,
        load_hierarchical_prototypes,
        predict_labels,
        list_images,
    )
except Exception:  # pragma: no cover
    def load_reference_embeddings(
        emb_path: Path,
    ) -> Tuple[torch.Tensor, List[str], List[str]]:
        data = torch.load(emb_path, map_location="cpu")
        emb: torch.Tensor = data["embeddings"]  # type: ignore[assignment]
        labels: List[str] = list(data["labels"])  # type: ignore[arg-type]
        image_paths_list = list(data["image_paths"])  # type: ignore[arg-type]
        image_paths: List[str] = image_paths_list
        return emb, labels, image_paths

    def load_category_metadata(csv_path: Path) -> Dict[str, Dict[str, str]]:
        import csv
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

    def load_hierarchical_prototypes(proto_path: Path):
        data = torch.load(proto_path, map_location="cpu")

        def _extract(key: str):
            block = data.get(key)
            if not block or block.get("embeddings") is None:
                return None
            return block["embeddings"], block["labels"]

        return (
            _extract("part_centroids"),
            _extract("subcat_centroids"),
            _extract("bigcat_centroids"),
        )

    def list_images(folder: Path) -> List[Path]:
        imgs: List[Path] = []
        for ext in IMAGE_EXTENSIONS:
            imgs.extend(folder.rglob(f"*{ext}"))
        imgs = [p for p in imgs if not p.name.startswith("._")]
        return sorted(imgs)

    def predict_labels(
        target_images: List[Path],
        model_name: str = "ViT-B/32",
        category_meta: Optional[Dict[str, Dict[str, str]]] = None,
        part_centroids: Optional[Tuple[torch.Tensor, List[str]]] = None,
        subcat_centroids: Optional[Tuple[torch.Tensor, List[str]]] = None,
        bigcat_centroids: Optional[Tuple[torch.Tensor, List[str]]] = None,
        part_threshold: float = 0.35,
        subcat_threshold: float = 0.30,
    ) -> List[Dict[str, str]]:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load(model_name, device=device, jit=False)
        results: List[Dict[str, str]] = []
        for img_path in target_images:
            img = Image.open(img_path).convert("RGB")
            image_tensor = preprocess(img).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = model.encode_image(image_tensor).squeeze().cpu()
            emb = torch.nn.functional.normalize(emb.unsqueeze(0), dim=1)
            entry: Dict[str, str] = {"image": str(img_path)}
            decided = False
            if part_centroids is not None:
                part_mat, part_labels = part_centroids
                sims = emb @ part_mat.T
                idx = int(torch.argmax(sims, dim=1).item())
                conf = float(sims[0, idx].item())
                if conf >= part_threshold:
                    pid = part_labels[idx]
                    entry.update({
                        "predicted_label": pid,
                        "confidence": f"{conf:.4f}",
                        "hierarchical_level": "part",
                    })
                    if category_meta and pid in category_meta:
                        entry["big_category"] = category_meta[pid]["bigcat"]
                        entry["sub_category"] = category_meta[pid]["subcat"]
                    results.append(entry)
                    decided = True
            if decided:
                continue
            if subcat_centroids is not None:
                sub_mat, sub_labels = subcat_centroids
                sims = emb @ sub_mat.T
                idx = int(torch.argmax(sims, dim=1).item())
                conf = float(sims[0, idx].item())
                if conf >= subcat_threshold:
                    sc = sub_labels[idx]
                    entry.update({
                        "predicted_label": "",
                        "confidence": f"{conf:.4f}",
                        "hierarchical_level": "sub_category",
                        "sub_category": sc,
                    })
                    if category_meta:
                        for pid, m in category_meta.items():
                            if m.get("subcat") == sc:
                                entry["big_category"] = m.get("bigcat", "")
                                break
                    results.append(entry)
                    continue
            if bigcat_centroids is not None:
                big_mat, big_labels = bigcat_centroids
                sims = emb @ big_mat.T
                idx = int(torch.argmax(sims, dim=1).item())
                conf = float(sims[0, idx].item())
                bc = big_labels[idx]
                entry.update({
                    "predicted_label": "",
                    "confidence": f"{conf:.4f}",
                    "hierarchical_level": "big_category",
                    "big_category": bc,
                })
                results.append(entry)
                continue
            entry.update({
                "predicted_label": "",
                "confidence": f"{0.0:.4f}",
                "hierarchical_level": "unknown",
            })
            results.append(entry)
        return results


def collect_directories_with_images(root: Path) -> List[Path]:
    """Return all directories (including root) that contain >= 1 image."""
    if not root.exists():
        raise FileNotFoundError(f"Root '{root}' does not exist.")
    dirs: Set[Path] = set()
    for ext in IMAGE_EXTENSIONS:
        for img in root.rglob(f"*{ext}"):
            if img.name.startswith("._"):
                continue
            dirs.add(img.parent)
    # Include root if it directly has images
    return sorted(dirs)


def sanitize_rel_path(rel: Path) -> str:
    """Convert a relative path to a filename-safe string."""
    parts = [p for p in rel.parts if p]
    if not parts:
        return "root"
    return "__".join(parts)


def build_on_the_fly_centroids(
    ref_embeddings: torch.Tensor,
    ref_labels: List[str],
    category_meta: Optional[Dict[str, Dict[str, str]]],
) -> Tuple[
    Tuple[torch.Tensor, List[str]],
    Optional[Tuple[torch.Tensor, List[str]]],
    Optional[Tuple[torch.Tensor, List[str]]],
]:
    grouped: Dict[str, List[torch.Tensor]] = defaultdict(list)
    for emb, pid in zip(ref_embeddings, ref_labels):
        grouped[str(pid)].append(emb)
    part_labels_sorted = sorted(grouped.keys())
    part_mat = []
    for pid in part_labels_sorted:
        stack = torch.stack(grouped[pid], dim=0)
        part_mat.append(stack.mean(dim=0))
    part_mat_t = torch.stack(part_mat, dim=0)
    part_mat_t = torch.nn.functional.normalize(part_mat_t, dim=1)
    part_centroids = (part_mat_t, part_labels_sorted)

    subcat_centroids = None
    bigcat_centroids = None
    if category_meta:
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
            sub_centroids_list = []
            for sc in sub_labels_sorted:
                stack = torch.stack(sub_groups[sc], dim=0)
                sub_centroids_list.append(stack.mean(dim=0))
            sub_mat_t = torch.stack(sub_centroids_list, dim=0)
            sub_mat_t = torch.nn.functional.normalize(sub_mat_t, dim=1)
            subcat_centroids = (sub_mat_t, sub_labels_sorted)
        if big_groups:
            big_labels_sorted = sorted(big_groups.keys())
            big_centroids_list = []
            for bc in big_labels_sorted:
                stack = torch.stack(big_groups[bc], dim=0)
                big_centroids_list.append(stack.mean(dim=0))
            big_mat_t = torch.stack(big_centroids_list, dim=0)
            big_mat_t = torch.nn.functional.normalize(big_mat_t, dim=1)
            bigcat_centroids = (big_mat_t, big_labels_sorted)
    return part_centroids, subcat_centroids, bigcat_centroids


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Batch predict each folder under a root path. "
            "Produces one JSON file per folder."
        )
    )
    parser.add_argument(
        "root",
        type=str,
        help="Root directory containing subfolders with images.",
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        default=str(Path("models") / "embeddings.pt"),
        help="Path to precomputed embeddings.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path("models") / "folder_predictions"),
        help="Directory to write per-folder prediction JSON files.",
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
        help="Enable hierarchical prototypes (part→subcat→bigcat) fallback.",
    )
    parser.add_argument(
        "--prototypes",
        type=str,
        default=None,
        help="Optional prebuilt hierarchical_prototypes.pt path.",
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
        help="Optional CSV for metadata (ID,bigcat,subcat).",
    )
    parser.add_argument(
        "--multi-crop",
        type=int,
        default=1,
        help=(
            "Number of crops to average (1=single, 5=center+corners)."
        ),
    )
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Root '{root}' does not exist.")

    emb_path = Path(args.embeddings)
    if not emb_path.exists():
        raise FileNotFoundError(f"Embeddings file '{emb_path}' not found.")

    ref_embeddings, ref_labels, _ = load_reference_embeddings(emb_path)

    # Metadata
    category_meta = None
    if args.labels_csv:
        csv_path = Path(args.labels_csv)
        if csv_path.exists():
            category_meta = load_category_metadata(csv_path)
            print(
                f"Loaded category metadata for {len(category_meta)} parts."
            )
        else:
            print(
                f"Warning: labels CSV '{csv_path}' not found. "
                "Skipping metadata."
            )

    # Hierarchical centroids
    part_centroids = None
    subcat_centroids = None
    bigcat_centroids = None
    if args.use_hierarchy:
        if args.prototypes:
            proto_path = Path(args.prototypes)
            if proto_path.exists():
                part_centroids, subcat_centroids, bigcat_centroids = (
                    load_hierarchical_prototypes(proto_path)
                )
                print(f"Loaded prototypes from {proto_path}")
            else:
                print(
                    f"Warning: prototypes file '{proto_path}' not found. "
                    "Will compute on the fly."
                )
        if part_centroids is None:
            part_centroids, subcat_centroids, bigcat_centroids = (
                build_on_the_fly_centroids(
                    ref_embeddings,
                    ref_labels,
                    category_meta,
                )
            )
            print("Computed hierarchical centroids on the fly.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect directories that contain images
    candidate_dirs = collect_directories_with_images(root)
    if not candidate_dirs:
        exts = ", ".join(IMAGE_EXTENSIONS)
        raise ValueError(
            f"No images found under '{root}' with extensions {exts}."
        )

    print(f"Found {len(candidate_dirs)} folders with images.")

    # Predict per folder
    for folder in candidate_dirs:
        rel = folder.relative_to(root) if folder != root else Path("")
        name = sanitize_rel_path(rel)
        images = [
            p for p in list_images(folder) if p.parent == folder
        ]  # Only direct images in this folder
        if not images:
            continue  # skip if images only in deeper subdirs
        preds = predict_labels(
            images,
            model_name=args.model,
            category_meta=category_meta,
            part_centroids=part_centroids,
            subcat_centroids=subcat_centroids,
            bigcat_centroids=bigcat_centroids,
            part_threshold=args.part_threshold,
            subcat_threshold=args.subcat_threshold,
        )
        out_path = output_dir / f"{name}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(preds, f, indent=2)
        print(f"Wrote {len(preds)} predictions -> {out_path}")

    print(f"Per-folder prediction complete. Output directory: {output_dir}")


if __name__ == "__main__":
    main()
