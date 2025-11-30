import argparse
import json
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import clip


def _to_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=2)
def _load_model(
    model_name: str = "ViT-B/32",
) -> Tuple[torch.nn.Module, Callable]:
    device = _to_device()
    model, preprocess = clip.load(model_name, device=device, jit=False)
    model.eval()
    return model, preprocess


def _extract_patch_embeddings(
    model: clip.model.CLIP,
    image_tensor: torch.Tensor,
) -> torch.Tensor:
    visual = model.visual
    if not hasattr(visual, "conv1"):
        raise NotImplementedError(
            "Patch extraction is only implemented for ViT-based CLIP models."
        )

    x = visual.conv1(image_tensor)  # shape [B, width, grid, grid]
    x = x.reshape(x.shape[0], x.shape[1], -1)  # [B, width, grid**2]
    x = x.permute(0, 2, 1)  # [B, grid**2, width]

    class_embedding = visual.class_embedding.to(x.dtype)
    batch_class = class_embedding + torch.zeros(
        x.shape[0],
        1,
        x.shape[-1],
        device=x.device,
        dtype=x.dtype,
    )
    x = torch.cat([batch_class, x], dim=1)  # prepend CLS token
    x = x + visual.positional_embedding.to(x.dtype)
    x = visual.ln_pre(x)

    x = x.permute(1, 0, 2)  # NLD -> LND
    x = visual.transformer(x)
    x = x.permute(1, 0, 2)

    x = visual.ln_post(x)
    if visual.proj is not None:
        x = x @ visual.proj

    # Remove CLS token, keep patch embeddings only
    patch_embeddings = x[:, 1:, :]  # [B, num_patches, dim]
    return patch_embeddings


def _preprocess_image(
    image_path: str,
    preprocess,
    device: torch.device,
) -> Tuple[Image.Image, torch.Tensor]:
    image = Image.open(image_path).convert("RGB")
    image_tensor = preprocess(image).unsqueeze(0).to(device)
    return image, image_tensor


def _compute_heatmaps(
    patch_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    original_size: Tuple[int, int],
) -> np.ndarray:
    # Normalize embeddings
    patch_norm = F.normalize(patch_embeddings, dim=-1)  # [1, patches, dim]
    text_norm = F.normalize(text_embeddings, dim=-1)  # [num_prompts, dim]

    similarities = patch_norm @ text_norm.T  # [1, patches, num_prompts]
    similarities = (
        similarities.squeeze(0).detach().cpu().numpy()
    )  # [patches, num_prompts]

    num_patches, num_prompts = similarities.shape
    grid_size = int(np.sqrt(num_patches))
    if grid_size * grid_size != num_patches:
        raise ValueError("Patch embeddings do not form a square grid.")

    heatmaps = []
    width, height = original_size
    for prompt_idx in range(num_prompts):
        patch_map = similarities[:, prompt_idx].reshape(grid_size, grid_size)
        resized = cv2.resize(
            patch_map,
            (width, height),
            interpolation=cv2.INTER_CUBIC,
        )
        heatmaps.append(resized.astype(np.float32))

    return np.stack(heatmaps, axis=0)  # [num_prompts, H, W]


def _analyze_heatmap(
    heatmap: np.ndarray,
    threshold: float,
) -> Dict[str, Optional[float]]:
    mask = (heatmap >= threshold).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    if num_labels <= 1:
        return {
            "component_count": 0,
            "confidence": None,
            "mask": np.zeros_like(heatmap, dtype=np.uint8),
        }

    component_areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = 1 + np.argmax(component_areas)
    component_mask = (labels == largest_idx).astype(np.uint8)
    avg_confidence = float(heatmap[component_mask.astype(bool)].mean())

    return {
        "component_count": num_labels - 1,
        "confidence": avg_confidence,
        "mask": component_mask,
    }


def classify_lego_image(
    image_path: str,
    prompts: List[str],
    threshold: float = 0.25,
    model_name: str = "ViT-B/32",
) -> Dict[str, Optional[object]]:
    if not prompts:
        raise ValueError("Prompts list cannot be empty.")

    model, preprocess = _load_model(model_name)
    device = next(model.parameters()).device

    image, image_tensor = _preprocess_image(image_path, preprocess, device)
    width, height = image.size

    with torch.no_grad():
        patch_embeddings = _extract_patch_embeddings(model, image_tensor)
        text_tokens = clip.tokenize(prompts).to(device)
        text_embeddings = model.encode_text(text_tokens)

    heatmaps = _compute_heatmaps(
        patch_embeddings,
        text_embeddings,
        (width, height),
    )

    best_result: Dict[str, Optional[object]] = {
        "accepted": False,
        "class_label": None,
        "confidence": 0.0,
        "mask": np.zeros((height, width), dtype=np.uint8),
        "heatmap": np.zeros((height, width), dtype=np.float32),
    }

    for idx, prompt in enumerate(prompts):
        analysis = _analyze_heatmap(heatmaps[idx], threshold)
        confidence = analysis["confidence"]

        if confidence is None:
            continue

        multiple_components = analysis["component_count"] > 1
        if confidence > best_result["confidence"]:
            best_result.update(
                {
                    "class_label": prompt,
                    "confidence": confidence,
                    "mask": analysis["mask"].astype(np.uint8),
                    "heatmap": heatmaps[idx],
                    "accepted": (
                        (confidence >= threshold) and not multiple_components
                    ),
                }
            )

            if multiple_components:
                best_result["accepted"] = False

    # Reject if no confidence exceeds threshold
    if best_result["confidence"] < threshold:
        best_result["accepted"] = False

    return best_result


def create_similarity_overlay(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.6,
) -> np.ndarray:
    if image.shape[2] == 3:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image_bgr = image

    normalized_heatmap = heatmap - heatmap.min()
    if normalized_heatmap.max() > 0:
        normalized_heatmap /= normalized_heatmap.max()

    heatmap_uint8 = (normalized_heatmap * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(colored, alpha, image_bgr, 1 - alpha, 0)
    return overlay


def _main():
    parser = argparse.ArgumentParser(
        description=("CLIP-based Lego piece classifier."),
    )

    parser.add_argument(
        "image_path",
        type=str,
        help="Path to the Lego image.",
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
        help="List of text prompts describing Lego parts.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Similarity threshold for detection.",
    )

    parser.add_argument(
        "--output-mask",
        type=str,
        default="mask.png",
        help="Path to save the binary mask image.",
    )

    parser.add_argument(
        "--output-overlay",
        type=str,
        default="overlay.png",
        help="Path to save the overlay visualization.",
    )

    args = parser.parse_args()

    result = classify_lego_image(
        args.image_path,
        args.prompts,
        threshold=args.threshold,
    )

    # Build a serializable summary for printing
    summary = {}
    for k, v in result.items():
        if k in {"mask", "heatmap"}:
            try:
                shape = np.array(v).shape
                summary[k] = f"<ndarray shape {shape}>"
            except Exception:
                summary[k] = "<ndarray>"
        else:
            summary[k] = v

    print(json.dumps(summary, indent=2))

    original = np.array(Image.open(args.image_path).convert("RGB"))
    overlay = create_similarity_overlay(original, result["heatmap"])

    cv2.imwrite(args.output_mask, (result["mask"] * 255).astype(np.uint8))
    cv2.imwrite(args.output_overlay, overlay)
    print(
        f"Saved mask to {args.output_mask} and "
        f"overlay to {args.output_overlay}"
    )


if __name__ == "__main__":
    _main()
