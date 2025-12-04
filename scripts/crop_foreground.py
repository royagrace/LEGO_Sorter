"""
Simple foreground extraction using OpenCV.
Crops to the largest contour bounding box to isolate the main object.
"""
import argparse
from pathlib import Path
from typing import Optional

import cv2
from PIL import Image


def extract_foreground_bbox(
    img_path: Path,
    padding: int = 20,
) -> Optional[Image.Image]:
    """
    Extract foreground by finding largest contour and cropping to its bbox.
    Returns PIL Image of the cropped region, or None if extraction fails.
    """
    img_cv = cv2.imread(str(img_path))
    if img_cv is None:
        return None

    # Convert to grayscale
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Otsu's thresholding
    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Find contours
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    # Find largest contour by area
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    # Add padding
    h_img, w_img = img_cv.shape[:2]
    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(w_img - x, w + 2 * padding)
    h = min(h_img - y, h + 2 * padding)

    # Crop
    cropped_cv = img_cv[y:y + h, x:x + w]

    # Convert back to PIL
    cropped_rgb = cv2.cvtColor(cropped_cv, cv2.COLOR_BGR2RGB)
    return Image.fromarray(cropped_rgb)


def main():
    parser = argparse.ArgumentParser(
        description="Crop foreground from images using largest contour."
    )
    parser.add_argument(
        "input",
        type=str,
        help="Input image or directory of images.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for cropped images.",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=20,
        help="Padding around detected bounding box.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)

    if input_path.is_file():
        # Single image
        cropped = extract_foreground_bbox(input_path, padding=args.padding)
        if cropped is None:
            print(f"Failed to extract foreground from {input_path}")
            return

        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(out_path)
            print(f"Saved cropped image to {out_path}")
        else:
            cropped.show()

    elif input_path.is_dir():
        # Batch directory
        if not args.output:
            print("Error: --output required for directory input.")
            return

        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)

        exts = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
        images = [
            p for p in input_path.rglob("*") if p.suffix.lower() in exts
        ]

        for img_path in images:
            cropped = extract_foreground_bbox(img_path, padding=args.padding)
            if cropped is None:
                print(f"Skipped {img_path}")
                continue

            rel = img_path.relative_to(input_path)
            out_path = out_dir / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(out_path)
            print(f"Cropped {rel}")

        print(f"Done! Cropped images saved to {out_dir}")

    else:
        print(f"Input path '{input_path}' is not a file or directory.")


if __name__ == "__main__":
    main()
