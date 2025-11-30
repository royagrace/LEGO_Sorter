import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm


def load_embeddings(emb_path: Path) -> Tuple[torch.Tensor, List[str]]:
    data = torch.load(emb_path, map_location="cpu")
    embeddings: torch.Tensor = data["embeddings"]  # [N, D]
    labels: List[str] = list(map(str, data["labels"]))  # part IDs as strings
    return embeddings, labels


def load_category_csv(csv_path: Path) -> Dict[str, Dict[str, str]]:
    meta: Dict[str, Dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row.get("ID", "").strip()
            if not pid:
                continue
            meta[pid] = {
                "bigcat": row.get("bigcat", "").strip(),
                "subcat": row.get("subcat", "").strip(),
            }
    return meta


def compute_centroids(
    embeddings: torch.Tensor,
    labels: List[str],
    category_meta: Dict[str, Dict[str, str]],
) -> Dict[str, Dict[str, object]]:
    # Part centroids
    print("Computing part-level centroids...")
    part_groups: Dict[str, List[torch.Tensor]] = defaultdict(list)
    for emb, pid in tqdm(
        zip(embeddings, labels),
        total=len(labels),
        desc="Grouping by part ID",
    ):
        part_groups[pid].append(emb)

    part_ids = sorted(part_groups.keys())
    part_mat = []
    for pid in tqdm(part_ids, desc="Computing part centroids"):
        stack = torch.stack(part_groups[pid], dim=0)
        part_mat.append(stack.mean(dim=0))
    part_mat_t = torch.stack(part_mat, dim=0)
    part_mat_t = torch.nn.functional.normalize(part_mat_t, dim=1)
    print(f"Created {len(part_ids)} part centroids.")

    # Subcategory centroids
    print("Computing subcategory centroids...")
    sub_groups: Dict[str, List[torch.Tensor]] = defaultdict(list)
    big_groups: Dict[str, List[torch.Tensor]] = defaultdict(list)
    for emb, pid in tqdm(
        zip(embeddings, labels),
        total=len(labels),
        desc="Grouping by category",
    ):
        meta = category_meta.get(pid)
        if not meta:
            continue
        sc = meta.get("subcat", "")
        bc = meta.get("bigcat", "")
        if sc:
            sub_groups[sc].append(emb)
        if bc:
            big_groups[bc].append(emb)

    sub_ids = sorted(sub_groups.keys())
    sub_mat_t = None
    if sub_ids:
        sub_mat = []
        for sc in tqdm(sub_ids, desc="Computing subcat centroids"):
            stack = torch.stack(sub_groups[sc], dim=0)
            sub_mat.append(stack.mean(dim=0))
        sub_mat_t = torch.stack(sub_mat, dim=0)
        sub_mat_t = torch.nn.functional.normalize(sub_mat_t, dim=1)
        print(f"Created {len(sub_ids)} subcategory centroids.")

    # Big category centroids
    print("Computing big category centroids...")
    big_ids = sorted(big_groups.keys())
    big_mat_t = None
    if big_ids:
        big_mat = []
        for bc in tqdm(big_ids, desc="Computing bigcat centroids"):
            stack = torch.stack(big_groups[bc], dim=0)
            big_mat.append(stack.mean(dim=0))
        big_mat_t = torch.stack(big_mat, dim=0)
        big_mat_t = torch.nn.functional.normalize(big_mat_t, dim=1)
        print(f"Created {len(big_ids)} big category centroids.")

    result = {
        "part_centroids": {
            "labels": part_ids,
            "embeddings": part_mat_t,
        },
        "subcat_centroids": {
            "labels": sub_ids,
            "embeddings": sub_mat_t,
        },
        "bigcat_centroids": {
            "labels": big_ids,
            "embeddings": big_mat_t,
        },
    }
    return result


def _main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build hierarchical prototypes (part/subcat/bigcat) from "
            "embeddings and a category CSV, and save to "
            "models/hierarchical_prototypes.pt"
        )
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        default=str(Path("models") / "embeddings.pt"),
        help="Path to embeddings.pt (with 'embeddings' and 'labels').",
    )
    parser.add_argument(
        "--labels-csv",
        type=str,
        default=str(Path("data") / "lego_part_categories_big.csv"),
        help="CSV with columns including ID,bigcat,subcat.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path("models") / "hierarchical_prototypes.pt"),
        help="Where to save the prototypes file.",
    )
    args = parser.parse_args()

    emb_path = Path(args.embeddings)
    csv_path = Path(args.labels_csv)
    out_path = Path(args.output)

    if not emb_path.exists():
        raise FileNotFoundError(f"Embeddings file '{emb_path}' not found.")
    if not csv_path.exists():
        raise FileNotFoundError(f"Labels CSV '{csv_path}' not found.")

    print(f"Loading embeddings from {emb_path}...")
    embeddings, labels = load_embeddings(emb_path)
    print(f"Loaded {len(labels)} embeddings.")

    print(f"Loading category metadata from {csv_path}...")
    category_meta = load_category_csv(csv_path)
    print(f"Loaded metadata for {len(category_meta)} parts.")

    print("\nBuilding hierarchical prototypes...")
    prototypes = compute_centroids(embeddings, labels, category_meta)

    print(f"\nSaving prototypes to {out_path}...")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(prototypes, out_path)
    print(f"Done! Hierarchical prototypes saved to {out_path}")


if __name__ == "__main__":
    _main()
