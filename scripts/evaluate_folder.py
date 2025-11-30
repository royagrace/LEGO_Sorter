import argparse
import csv
from pathlib import Path
from typing import Iterable, List, Sequence

from lego_classifier import classify_lego_image


def iter_images(folder: Path, extensions: Sequence[str]) -> Iterable[Path]:
    for ext in extensions:
        yield from folder.rglob(f"*{ext}")


def evaluate_folder(
    folder_path: str,
    prompts: List[str],
    threshold: float,
    output_csv: str,
    extensions: Sequence[str] = (".jpg", ".jpeg", ".png", ".bmp", ".gif"),
) -> None:
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder '{folder}' does not exist.")

    images = sorted(set(iter_images(folder, extensions)))
    if not images:
        exts = ", ".join(extensions)
        raise ValueError(
            f"No images found in '{folder}' with extensions {exts}."
        )

    csv_path = Path(output_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["filename", "prediction", "confidence", "accepted"])

        for image_path in images:
            image_str = str(image_path)
            result = classify_lego_image(
                image_str,
                prompts,
                threshold=threshold,
            )

            writer.writerow(
                [
                    str(image_path.relative_to(folder)),
                    result["class_label"] or "",
                    f"{result['confidence']:.4f}",
                    "accepted" if result["accepted"] else "rejected",
                ]
            )


def _main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate CLIP-based Lego classifier over a folder of images."
        )
    )

    parser.add_argument(
        "folder",
        type=str,
        help="Folder containing Lego images.",
    )

    default_prompts = [
        "red 2x4 brick",
        "blue plate",
        "minifigure torso",
        "background",
    ]

    parser.add_argument(
        "--prompts",
        nargs="+",
        default=default_prompts,
        help="Text prompts describing Lego parts.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Similarity threshold.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_results.csv",
        help="Path for CSV output.",
    )

    args = parser.parse_args()

    evaluate_folder(args.folder, args.prompts, args.threshold, args.output)
    print(f"Wrote evaluation results to {args.output}")


if __name__ == "__main__":
    _main()
