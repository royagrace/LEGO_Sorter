import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional
import csv
import torch


def load_dataset_index(index_path: Path) -> Dict[str, str]:
    """
    Load dataset index and return mapping: image_path -> class_id.
    """
    with index_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    
    ground_truth: Dict[str, str] = {}
    for entry in data:
        img_path = Path(entry["image_path"])
        ground_truth[str(img_path)] = entry["class_id"]
    
    return ground_truth


def load_predictions(pred_path: Path) -> Dict[str, Dict[str, str]]:
    """
    Load predictions and return mapping: image_path -> prediction info.
    """
    with pred_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    
    predictions: Dict[str, Dict[str, str]] = {}
    for entry in data:
        img_path = Path(entry["image"])
        predictions[str(img_path)] = entry
    
    return predictions


def load_category_metadata(
    csv_path: Optional[Path],
) -> Dict[str, Dict[str, str]]:
    """Load part_id -> {bigcat, subcat} mapping from CSV if provided."""
    if csv_path is None:
        return {}
    if not csv_path.exists():
        return {}
    meta: Dict[str, Dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            part_id = row.get("ID", "").strip()
            if not part_id:
                continue
            meta[part_id] = {
                "bigcat": row.get("bigcat", "").strip(),
                "subcat": row.get("subcat", "").strip(),
            }
    return meta


def load_training_parts_from_embeddings(
    embeddings_path: Optional[Path],
) -> List[str]:
    """Load list of part IDs present in training embeddings, if file exists."""
    if embeddings_path is None:
        return []
    if not embeddings_path.exists():
        return []
    data = torch.load(embeddings_path, map_location="cpu")
    labels = list(map(str, data.get("labels", [])))
    return labels


def normalize_path(path_str: str) -> str:
    """Normalize path for comparison (lowercase, forward slashes)."""
    return str(Path(path_str)).lower().replace("\\", "/")


def evaluate_accuracy(
    ground_truth: Dict[str, str],
    predictions: Dict[str, Dict[str, str]],
    category_meta: Dict[str, Dict[str, str]],
    training_parts: List[str],
) -> Dict:
    """
    Compare predictions against ground truth.
    Returns dict with overall and per-class metrics.
    """
    # Normalize paths for matching
    gt_normalized = {
        normalize_path(k): v for k, v in ground_truth.items()
    }
    pred_normalized = {
        normalize_path(k): v for k, v in predictions.items()
    }
    
    # Find common images
    common_paths = set(gt_normalized.keys()) & set(pred_normalized.keys())
    
    if not common_paths:
        return {
            "error": "No matching images between dataset and predictions",
            "ground_truth_count": len(gt_normalized),
            "predictions_count": len(pred_normalized),
        }
    
    # Overall metrics
    total = len(common_paths)
    correct = 0
    correct_part = 0

    # Per-class metrics
    class_stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "correct": 0}
    )
    
    # Hierarchical level breakdown
    level_counts: Dict[str, int] = defaultdict(int)
    level_correct: Dict[str, int] = defaultdict(int)
    
    # Track misclassifications
    misclassifications: List[Dict[str, str]] = []

    correct_subcat = 0
    correct_bigcat = 0

    # New part (image-level) metrics
    training_set = set(training_parts)
    new_images_total = 0
    new_images_correct = 0

    for img_path in common_paths:
        true_label = gt_normalized[img_path]
        pred_entry = pred_normalized[img_path]
        pred_label = pred_entry.get("predicted_label", "")
        hier_level = pred_entry.get("hierarchical_level", "")
        pred_subcat = pred_entry.get("sub_category", "")
        pred_bigcat = pred_entry.get("big_category", "")
        
        class_stats[true_label]["total"] += 1
        level_counts[hier_level] += 1

        # True category metadata (for category accuracy)
        true_meta = category_meta.get(true_label, {})
        true_sc = true_meta.get("subcat", "")
        true_bc = true_meta.get("bigcat", "")

        # New part image tracking
        is_new_part = true_label not in training_set
        if is_new_part:
            new_images_total += 1
        
        # Check part-level match
        if pred_label == true_label:
            correct += 1
            correct_part += 1
            class_stats[true_label]["correct"] += 1
            level_correct[hier_level] += 1
        else:
            # Track misclassification
            misclassifications.append({
                "image": img_path,
                "true_label": true_label,
                "predicted_label": pred_label,
                "hierarchical_level": hier_level,
                "confidence": pred_entry.get("confidence", ""),
                "predicted_subcat": pred_subcat,
                "predicted_bigcat": pred_bigcat,
            })
            
            if hier_level in ["sub_category", "big_category"]:
                level_correct[hier_level] += 1

        # Category correctness (independent of part correctness)
        if pred_subcat and true_sc and pred_subcat == true_sc:
            correct_subcat += 1
        if pred_bigcat and true_bc and pred_bigcat == true_bc:
            correct_bigcat += 1

        # If part is correct and it's a new part image, count it
        if pred_label == true_label and is_new_part:
            new_images_correct += 1
    
    # Calculate per-class accuracy
    per_class_accuracy = {}
    for class_id, stats in class_stats.items():
        if stats["total"] > 0:
            acc = stats["correct"] / stats["total"]
            per_class_accuracy[class_id] = {
                "accuracy": f"{acc:.4f}",
                "correct": stats["correct"],
                "total": stats["total"],
            }
    
    # Sort by accuracy (worst first for easier review)
    sorted_classes = sorted(
        per_class_accuracy.items(),
        key=lambda x: float(x[1]["accuracy"]),
    )
    
    # Calculate hierarchical accuracy
    hierarchical_accuracy = {}
    for level, count in level_counts.items():
        if count > 0:
            acc = level_correct[level] / count
            hierarchical_accuracy[level] = {
                "accuracy": f"{acc:.4f}",
                "correct": level_correct[level],
                "total": count,
            }

    # Category correctness (overall, regardless of hierarchical_level)
    subcat_accuracy = {
        "accuracy": f"{(correct_subcat / total) if total else 0:.4f}",
        "correct": correct_subcat,
        "total": total,
    }
    bigcat_accuracy = {
        "accuracy": f"{(correct_bigcat / total) if total else 0:.4f}",
        "correct": correct_bigcat,
        "total": total,
    }

    # Seen vs new parts
    training_set = set(training_parts)
    test_parts = set(class_stats.keys())
    seen_parts = sorted([p for p in test_parts if p in training_set])
    new_parts = sorted([p for p in test_parts if p not in training_set])
    
    # Build summary (top of file fields)
    overall_pct = correct / total if total else 0.0
    part_pct = correct_part / total if total else 0.0
    subcat_pct = (correct_subcat / total) if total else 0.0
    bigcat_pct = (correct_bigcat / total) if total else 0.0

    summary = {
        "overall_accuracy": {
            "percent": f"{overall_pct:.4f}",
            "count": f"{correct}/{total}",
        },
        "part_number_accuracy": {
            "percent": f"{part_pct:.4f}",
            "count": f"{correct_part}/{total}",
        },
        "big_category_accuracy": {
            "percent": f"{bigcat_pct:.4f}",
            "count": f"{correct_bigcat}/{total}",
        },
        "sub_category_accuracy": {
            "percent": f"{subcat_pct:.4f}",
            "count": f"{correct_subcat}/{total}",
        },
        "new_parts_total_images": new_images_total,
        "new_parts_correct_images": new_images_correct,
    }

    report = {
        "summary": summary,
        "overall_accuracy": f"{overall_pct:.4f}",
        "correct": correct,
        "total": total,
        "images_matched": len(common_paths),
        "ground_truth_total": len(gt_normalized),
        "predictions_total": len(pred_normalized),
        "hierarchical_breakdown": hierarchical_accuracy,
        "subcategory_accuracy": subcat_accuracy,
        "bigcategory_accuracy": bigcat_accuracy,
        "per_class_accuracy": dict(sorted_classes),
        "worst_classes": dict(sorted_classes[:10]),
        "best_classes": dict(sorted_classes[-10:]),
        "misclassifications_count": len(misclassifications),
        "sample_misclassifications": misclassifications[:20],
        "seen_parts": seen_parts,
        "new_parts": new_parts,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate prediction accuracy against ground truth dataset."
        )
    )
    parser.add_argument(
        "dataset_index",
        type=str,
        help="Path to dataset index JSON (ground truth).",
    )
    parser.add_argument(
        "predictions",
        type=str,
        help="Path to predictions JSON.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/accuracy_report.json",
        help="Output path for accuracy report JSON.",
    )
    parser.add_argument(
        "--labels-csv",
        type=str,
        default=str(Path("data") / "lego_part_categories_big.csv"),
        help="CSV with part ID to bigcat/subcat mapping.",
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        default=str(Path("models") / "embeddings.pt"),
        help="Embeddings file to determine seen vs new parts.",
    )
    parser.add_argument(
        "--misclassifications",
        type=str,
        default=None,
        help=(
            "Optional: save full misclassifications list to separate JSON."
        ),
    )
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset_index)
    pred_path = Path(args.predictions)
    
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset index '{dataset_path}' not found.")
    if not pred_path.exists():
        raise FileNotFoundError(f"Predictions '{pred_path}' not found.")
    
    print("Loading dataset index...")
    ground_truth = load_dataset_index(dataset_path)
    print(f"Loaded {len(ground_truth)} ground truth labels.")
    
    print("Loading predictions...")
    predictions = load_predictions(pred_path)
    print(f"Loaded {len(predictions)} predictions.")
    
    # Load category metadata and training parts list
    labels_csv_path = Path(args.labels_csv) if args.labels_csv else None
    embeddings_path = Path(args.embeddings) if args.embeddings else None
    category_meta = load_category_metadata(labels_csv_path)
    training_parts = load_training_parts_from_embeddings(embeddings_path)

    print("Evaluating accuracy...")
    results = evaluate_accuracy(
        ground_truth,
        predictions,
        category_meta,
        training_parts,
    )
    
    if "error" in results:
        print(f"Error: {results['error']}")
        print(f"Ground truth images: {results['ground_truth_count']}")
        print(f"Prediction images: {results['predictions_count']}")
        return
    
    # Print summary
    print("\n" + "=" * 60)
    print("ACCURACY REPORT")
    print("=" * 60)
    print(
        f"Overall Accuracy: {results['overall_accuracy']} "
        f"({results['correct']}/{results['total']})"
    )
    print(f"Images matched: {results['images_matched']}")
    
    if results.get("hierarchical_breakdown"):
        print("\nHierarchical Level Breakdown:")
        for level, stats in results["hierarchical_breakdown"].items():
            print(
                f"  {level}: {stats['accuracy']} "
                f"({stats['correct']}/{stats['total']})"
            )
    
    print(f"\nTotal classes evaluated: {len(results['per_class_accuracy'])}")
    
    print("\nWorst 5 Classes:")
    for class_id, stats in list(results["worst_classes"].items())[:5]:
        print(
            f"  {class_id}: {stats['accuracy']} "
            f"({stats['correct']}/{stats['total']})"
        )
    
    print("\nBest 5 Classes:")
    for class_id, stats in list(results["best_classes"].items())[-5:]:
        print(
            f"  {class_id}: {stats['accuracy']} "
            f"({stats['correct']}/{stats['total']})"
        )
    
    print(
        f"\nMisclassifications: {results['misclassifications_count']} "
        f"(see report for details)"
    )
    
    # Save report
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull report saved to: {output_path}")
    
    # Save misclassifications if requested
    if args.misclassifications:
        misclass_path = Path(args.misclassifications)
        misclass_path.parent.mkdir(parents=True, exist_ok=True)
        # Get full list from results
        all_misclass = results.get("sample_misclassifications", [])
        with misclass_path.open("w", encoding="utf-8") as f:
            json.dump(all_misclass, f, indent=2)
        print(f"Misclassifications saved to: {misclass_path}")


if __name__ == "__main__":
    main()
