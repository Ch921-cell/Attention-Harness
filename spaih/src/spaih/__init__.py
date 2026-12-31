"""Attention Harness minimal attention-hook and Intrinsic Dashboard utilities."""

from spaih.attention import LastLayerAttentionHook
from spaih.dashboard import (
    internvl_find_closest_aspect_ratio,
    internvl_spatial_vector_to_grid,
    qwen_spatial_vector_to_grid,
    render_attention_trend_plot,
    render_spatial_heatmap_overlay,
)

__all__ = [
    "LastLayerAttentionHook",
    "internvl_find_closest_aspect_ratio",
    "internvl_spatial_vector_to_grid",
    "qwen_spatial_vector_to_grid",
    "render_attention_trend_plot",
    "render_spatial_heatmap_overlay",
]
