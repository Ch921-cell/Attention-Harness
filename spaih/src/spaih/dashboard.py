"""Intrinsic Dashboard rendering utilities: attention ratio curve and spatial heatmap."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

try:
    from matplotlib import colormaps
except Exception:  # pragma: no cover
    colormaps = None

RESAMPLING = getattr(Image, "Resampling", Image)


def render_attention_trend_plot(
    ratios: Sequence[float],
    decision_index: int,
    output_dir: str | Path,
) -> Path | None:
    """Render the token-level visual attention ratio curve G_j as a PNG."""
    if not ratios:
        return None

    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"monitor_review_{decision_index:03d}.png"

    x_values = list(range(len(ratios)))
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(x_values, [float(r) for r in ratios], color="#1f77b4", linewidth=1.5)
    ax.set_title(f"Visual Attention Ratio Curve (Review {decision_index})")
    ax.set_xlabel("Generated Content Token Index")
    ax.set_ylabel("Visual Attention Ratio")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return destination


def _fallback_2d_grid(values: np.ndarray, orig_size: tuple[int, int] | None = None) -> np.ndarray:
    n = int(values.size)
    if n <= 0:
        return np.zeros((1, 1), dtype=np.float32)
    target_aspect = (orig_size[0] / max(orig_size[1], 1)) if orig_size else 1.0
    best_h, best_w = 1, n
    best_diff = float("inf")
    for h in range(1, int(math.sqrt(n)) + 1):
        if n % h == 0:
            w = n // h
            diff = abs((w / h) - target_aspect)
            if diff < best_diff:
                best_diff = diff
                best_h, best_w = h, w
            diff_swap = abs((h / w) - target_aspect)
            if diff_swap < best_diff:
                best_diff = diff_swap
                best_h, best_w = w, h
    return values.reshape(best_h, best_w)


def qwen_spatial_vector_to_grid(
    spatial_vector: Any,
    image_grid_thw: Sequence[int] | None,
    merge_size: int = 2,
) -> np.ndarray:
    """Project 1D Qwen-VL image-token attention onto the 2D vision-token grid."""
    values = np.asarray(
        spatial_vector.detach().cpu().numpy()
        if hasattr(spatial_vector, "detach")
        else spatial_vector,
        dtype=np.float32,
    ).reshape(-1)
    if image_grid_thw is not None and len(image_grid_thw) == 3:
        t, grid_h, grid_w = [int(v) for v in image_grid_thw]
        merged_h = max(grid_h // max(merge_size, 1), 1)
        merged_w = max(grid_w // max(merge_size, 1), 1)
        expected = t * merged_h * merged_w
        if values.size == expected:
            grid = values.reshape(t, merged_h, merged_w)
            return grid[0] if t == 1 else grid.mean(axis=0)
    return _fallback_2d_grid(values)


def internvl_find_closest_aspect_ratio(
    orig_width: int,
    orig_height: int,
    min_num: int = 1,
    max_num: int = 6,
    image_size: int = 448,
) -> tuple[int, int]:
    """Match InternVL's dynamic tiling grid (cols, rows)."""
    aspect_ratio = orig_width / max(orig_height, 1)
    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda x: x[0] * x[1],
    )
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = orig_width * orig_height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best_ratio = ratio
    return best_ratio


def internvl_spatial_vector_to_grid(
    spatial_vector: Any,
    orig_size: tuple[int, int],
    num_image_token: int = 256,
    min_num: int = 1,
    max_num: int = 6,
    image_size: int = 448,
    use_thumbnail: bool = True,
) -> np.ndarray:
    """Inverse preprocessing transform mapping InternVL tile tokens back to 2D coordinates."""
    values = np.asarray(
        spatial_vector.detach().cpu().numpy()
        if hasattr(spatial_vector, "detach")
        else spatial_vector,
        dtype=np.float32,
    ).reshape(-1)
    orig_w, orig_h = int(orig_size[0]), int(orig_size[1])
    cols, rows = internvl_find_closest_aspect_ratio(
        orig_w, orig_h, min_num=min_num, max_num=max_num, image_size=image_size
    )
    blocks = cols * rows
    patch_side = int(round(math.sqrt(max(num_image_token, 1))))

    if patch_side * patch_side == num_image_token and values.size >= blocks * num_image_token:
        tile_count = values.size // num_image_token
        if tile_count * num_image_token == values.size and tile_count in (blocks, blocks + 1):
            tiled = (
                values[: blocks * num_image_token]
                .reshape(rows, cols, patch_side, patch_side)
                .transpose(0, 2, 1, 3)
                .reshape(rows * patch_side, cols * patch_side)
            )
            if tile_count == blocks + 1 and use_thumbnail and blocks != 1:
                thumb = values[blocks * num_image_token :].reshape(patch_side, patch_side)
                thumb_img = Image.fromarray(thumb, mode="F").resize(
                    (cols * patch_side, rows * patch_side),
                    resample=RESAMPLING.BILINEAR,
                )
                tiled = tiled + np.asarray(thumb_img, dtype=np.float32)
            return tiled

    return _fallback_2d_grid(values, orig_size=orig_size)


def _normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    values = np.asarray(heatmap, dtype=np.float32)
    minimum = float(values.min())
    maximum = float(values.max())
    if not math.isfinite(maximum) or maximum <= minimum:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - minimum) / (maximum - minimum), 0.0, 1.0)


def _apply_colormap(heatmap: np.ndarray, cmap_name: str = "turbo") -> np.ndarray:
    heatmap = np.clip(heatmap, 0.0, 1.0)
    if colormaps is not None and cmap_name in colormaps:
        rgba = colormaps[cmap_name](heatmap)
        return (rgba[..., :3] * 255).astype(np.uint8)
    r = np.interp(heatmap, [0.0, 0.35, 0.65, 1.0], [40, 40, 250, 255])
    g = np.interp(heatmap, [0.0, 0.35, 0.65, 1.0], [20, 190, 240, 220])
    b = np.interp(heatmap, [0.0, 0.35, 0.65, 1.0], [120, 255, 80, 20])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def render_spatial_heatmap_overlay(
    image_path: str | Path,
    spatial_grid: np.ndarray,
    decision_index: int,
    output_dir: str | Path,
    overlay_alpha: float = 0.68,
    heatmap_gamma: float = 0.85,
    cmap_name: str = "turbo",
) -> Path | None:
    """Render the step-level spatial attention heatmap Pi_j overlaid on the original image."""
    if spatial_grid is None or spatial_grid.size == 0:
        return None

    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"monitor_heatmap_{decision_index:03d}.png"

    normalized = _normalize_heatmap(spatial_grid)
    with Image.open(image_path) as raw_img:
        base_image = raw_img.convert("RGB")

    heat_u8 = (normalized * 255).astype(np.uint8)
    heat_image = Image.fromarray(heat_u8, mode="L").resize(base_image.size, RESAMPLING.BILINEAR)
    blur_radius = max(1.2, max(base_image.size) / 180.0)
    heat_image = heat_image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    heat = np.clip(np.asarray(heat_image, dtype=np.float32) / 255.0, 0.0, 1.0)

    color = _apply_colormap(heat, cmap_name)
    alpha_u8 = (np.clip(np.power(heat, heatmap_gamma) * overlay_alpha, 0.0, 1.0) * 255).astype(np.uint8)

    overlay = Image.fromarray(color, mode="RGB").convert("RGBA")
    overlay.putalpha(Image.fromarray(alpha_u8, mode="L"))
    composite = Image.alpha_composite(base_image.convert("RGBA"), overlay).convert("RGB")
    composite.save(destination, format="PNG")
    return destination
