"""
Evaluate MLP big category predictions against ground truth.

Usage:
    python scripts/evaluate_mlp_accuracy.py \\
        --ground-truth models/testing_dataset_index.json \\
        --predictions models/predictions_mlp.json \\
        --labels-csv data/lego_part_categories_big.csv
"""

import argparse
import json
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MLP big category predictions")
    parser.add_argument("--ground-truth", type=str,
                        default="models/testing_dataset_index.json",
                        help="Path to ground truth JSON")
    parser.add_argument("--predictions", type=str,
                        default="models/predictions_mlp.json",
                        help="Path to predictions JSON")
    parser.add_argument("--labels-csv", type=str,
                        default="data/lego_part_categories_big.csv",
                        help="Path to CSV with part categories")
    parser.add_argument("--output", type=str,
                        help="Optional: Path to save accuracy report JSON")

    args = parser.parse_args()

    # Load ground truth (list format)
    print("Loading ground truth...")
    with open(args.ground_truth, 'r') as f:
        ground_truth = json.load(f)

    # Load predictions (dict format)
    print("Loading predictions...")
    with open(args.predictions, 'r') as f:
        predictions = json.load(f)

    # Load part to big category mapping
    print("Loading category metadata...")
    df = pd.read_csv(args.labels_csv)
    part_to_bigcat = {str(row['ID']): row['bigcat']
                      for _, row in df.iterrows()}

    # Evaluate
    print("\nEvaluating...")
    correct = 0
    total = 0
    errors = []

    for item in ground_truth:
        image_path = item['image_path']
        true_part = item['class_id']

        # Skip if part not in CSV
        if true_part not in part_to_bigcat:
            continue

        true_category = part_to_bigcat[true_part]

        # Check if we have a prediction for this image
        if image_path not in predictions:
            errors.append({
                'image': image_path,
                'error': 'No prediction found'
            })
            total += 1
            continue

        pred = predictions[image_path]

        # Check for prediction errors
        if 'error' in pred:
            errors.append({
                'image': image_path,
                'error': pred['error']
            })
            total += 1
            continue

        # Compare categories
        pred_category = pred['predicted_category']
        total += 1

        if pred_category == true_category:
            correct += 1
        else:
            errors.append({
                'image': image_path,
                'true_part': true_part,
                'true_category': true_category,
                'pred_category': pred_category,
                'confidence': pred['confidence']
            })

    # Print results
    accuracy = 100 * correct / total if total > 0 else 0
    print("\n" + "="*60)
    print("MLP Big Category Accuracy Results")
    print("="*60)
    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Errors: {total - correct}")

    if errors and len(errors) <= 20:
        print(f"\n{'='*60}")
        print("Error Examples:")
        print(f"{'='*60}")
        for i, err in enumerate(errors[:20], 1):
            if 'true_category' in err:
                print(f"\n{i}. {err['image']}")
                print(f"   True: {err['true_category']} "
                      f"(part {err['true_part']})")
                print(f"   Pred: {err['pred_category']} "
                      f"(conf: {err['confidence']:.3f})")
            else:
                print(f"\n{i}. {err['image']}")
                print(f"   Error: {err['error']}")

    # Save report if output path specified
    if args.output:
        report = {
            "metric": "Big Category Accuracy",
            "description": ("MLP classifier prediction accuracy for "
                            "big category classification (12 categories)"),
            "summary": {
                "total_images": total,
                "correct": correct,
                "incorrect": total - correct,
                "accuracy": accuracy / 100,
                "accuracy_percent": f"{accuracy:.2f}%"
            },
            "errors": errors
        }

        with open(args.output, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"\nAccuracy report saved to: {args.output}")


if __name__ == "__main__":
    main()
