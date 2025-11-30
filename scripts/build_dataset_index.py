import argparse
import os
import json
from pathlib import Path
from load_labels import label_by_id

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.gif')


def build_index(dataset_path: str, output_path: str) -> None:
    dataset_index = []

    for root, dirs, files in os.walk(dataset_path):

        folder_name = Path(root).name

        # Only record folders that match known part IDs
        if folder_name not in label_by_id:
            continue

        class_id = folder_name

        for f in files:
            if f.startswith("._"):
                continue
            if f.lower().endswith(IMAGE_EXTENSIONS):
                image_path = str(Path(root) / f)
                dataset_index.append({
                    "image_path": image_path,
                    "class_id": class_id,
                    "label_text": label_by_id[class_id],
                })

    print(f"Found {len(dataset_index)} images.")

    with open(output_path, "w") as f:
        json.dump(dataset_index, f, indent=2)

    print(f"Saved dataset index → {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build dataset index from folder structure where "
            "folder names are part IDs."
        )
    )
    parser.add_argument(
        "dataset_path",
        type=str,
        help="Root directory containing part ID folders with images.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path("models") / "dataset_index.json"),
        help="Output path for dataset index JSON file.",
    )
    args = parser.parse_args()

    build_index(args.dataset_path, args.output)


if __name__ == "__main__":
    main()
