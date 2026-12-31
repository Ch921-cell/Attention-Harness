from __future__ import annotations

from typing import Any, List, Optional

import torch


class LastLayerAttentionHook:
    """Forward hook that records final-layer visual attention signals during decode.

    Computes both Intrinsic Dashboard signals from the final transformer layer
    averaged over all attention heads:
    - Token-count-normalized visual attention ratio ``r_t`` (Eq. 2).
    - Per-token image-normalized spatial distribution ``Pi_j`` (Eq. 3).
    """

    def __init__(self, model: Any, image_token_id: int, capture_impl: str = "eager") -> None:
        self.model = model
        self.image_token_id = image_token_id
        self.capture_impl = capture_impl
        self.pre_handle: Any = None
        self.post_handle: Any = None
        self.previous_impl: Optional[str] = None
        self.image_key_mask: Optional[torch.Tensor] = None
        self.ratios: List[float] = []
        self.spatial_distributions: List[torch.Tensor] = []
        self.samples: List[dict[str, Any]] = []
        self.last_shape: Optional[tuple[int, ...]] = None
        self.restored_impl: Optional[str] = None
        self.layer_name = "unresolved"
        self._layer_module: Any = None
        self._capture_active = False
        self._query_length: Optional[int] = None

    def register(self) -> None:
        if self.pre_handle is not None or self.post_handle is not None:
            return
        layer, layer_name = self._resolve_last_self_attn()
        self._layer_module = layer
        self.layer_name = layer_name
        self.pre_handle = layer.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
        self.post_handle = layer.register_forward_hook(self._hook)

    def remove(self) -> None:
        if self.pre_handle is not None:
            self.pre_handle.remove()
            self.pre_handle = None
        if self.post_handle is not None:
            self.post_handle.remove()
            self.post_handle = None

    def reset(self, input_ids: torch.Tensor) -> None:
        self.ratios = []
        self.spatial_distributions = []
        self.samples = []
        self.last_shape = None
        self.restored_impl = None
        self._capture_active = False
        self._query_length = None
        image_mask = input_ids.eq(self.image_token_id)
        self.image_key_mask = image_mask.to(device=input_ids.device)

    def latest_ratio(self, default: float = 0.0) -> float:
        if not self.ratios:
            return default
        return round(self.ratios[-1], 6)

    def ratio_trace(self) -> List[float]:
        return [round(ratio, 6) for ratio in self.ratios]

    def sample_trace(self) -> List[dict[str, Any]]:
        return [dict(sample) for sample in self.samples]

    def step_spatial_attention(
        self,
        indices: Optional[List[int]] = None,
        start_index: int = 0,
        end_index: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Average per-token normalized image attention over R_j (Eq. 3)."""
        if indices is not None:
            selected = [
                self.spatial_distributions[i]
                for i in indices
                if 0 <= i < len(self.spatial_distributions) and self.spatial_distributions[i].numel() > 0
            ]
        else:
            selected = [
                t for t in self.spatial_distributions[start_index:end_index] if t.numel() > 0
            ]
        if not selected:
            return None
        return torch.stack(selected, dim=0).mean(dim=0)

    def _resolve_last_self_attn(self) -> tuple[Any, str]:
        candidates = [
            (
                "model.language_model.layers[-1].self_attn",
                lambda model: model.model.language_model.layers[-1].self_attn,
            ),
            (
                "language_model.model.layers[-1].self_attn",
                lambda model: model.language_model.model.layers[-1].self_attn,
            ),
            (
                "language_model.layers[-1].self_attn",
                lambda model: model.language_model.layers[-1].self_attn,
            ),
            (
                "model.layers[-1].self_attn",
                lambda model: model.model.layers[-1].self_attn,
            ),
        ]
        for layer_name, resolver in candidates:
            try:
                return resolver(self.model), layer_name
            except Exception:
                continue
        raise AttributeError(
            "Could not resolve the final language self-attention module for attention capture."
        )

    def _pre_hook(self, module: Any, inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        # Full attention is too expensive for multimodal prefill. Capture only
        # the single-token decode calls used to build the monitor trace.
        self._capture_active = False
        self._query_length = self._infer_query_length(inputs, kwargs)
        if self._query_length != 1:
            self.previous_impl = None
            return

        self.previous_impl = getattr(module.config, "_attn_implementation", None)
        module.config._attn_implementation = self.capture_impl
        self._capture_active = True

    def _hook(self, module: Any, inputs: tuple[Any, ...], output: Any) -> None:
        if not self._capture_active:
            return

        try:
            attention = self._find_attention_tensor(output)
            if attention is None or self.image_key_mask is None:
                return

            self.last_shape = tuple(attention.shape)
            key_len = attention.shape[-1]
            mask = self.image_key_mask[:, :key_len]
            if mask.device != attention.device:
                mask = mask.to(device=attention.device)
            if mask.shape[-1] < key_len:
                pad_width = key_len - mask.shape[-1]
                pad = torch.zeros((mask.shape[0], pad_width), dtype=torch.bool, device=attention.device)
                mask = torch.cat([mask, pad], dim=-1)

            if not mask.any():
                self.ratios.append(0.0)
                self.spatial_distributions.append(torch.empty(0, dtype=torch.float32))
                self.samples.append(
                    {
                        "sample_index": len(self.samples) + 1,
                        "visual_attention_ratio": 0.0,
                        "raw_visual_attention_share": 0.0,
                        "attention_shape": list(attention.shape),
                        "query_length": int(attention.shape[-2]),
                        "key_length": int(attention.shape[-1]),
                        "capture_kind": "prefill" if attention.shape[-2] > 1 else "decode",
                    }
                )
                return

            eps = 1e-8
            # Final query token attention: [B, H, K]
            final_query_attention = attention[:, :, -1, :].detach().float()

            # Eq. (2): token-count-normalized visual attention ratio
            image_count = mask.sum(dim=-1, keepdim=True).float()
            non_image_mask = ~mask
            non_image_count = non_image_mask.sum(dim=-1, keepdim=True).float()
            image_mass = final_query_attention.masked_fill(~mask[:, None, :], 0.0).sum(dim=-1)
            non_image_mass = final_query_attention.masked_fill(mask[:, None, :], 0.0).sum(dim=-1)
            image_mean = image_mass / image_count.clamp_min(1.0)
            non_image_mean = non_image_mass / non_image_count.clamp_min(1.0)
            ratio = (image_mean / (non_image_mean + eps)).mean().item()
            raw_share = (image_mass / final_query_attention.sum(dim=-1).clamp_min(eps)).mean().item()

            # Eq. (3): per-token image-normalized spatial distribution averaged over heads
            img_attn = final_query_attention[0, :, mask[0]]  # [H, |V|]
            img_attn_norm = img_attn / (img_attn.sum(dim=-1, keepdim=True) + eps)
            token_spatial = img_attn_norm.mean(dim=0).cpu()

            self.ratios.append(float(ratio))
            self.spatial_distributions.append(token_spatial)
            self.samples.append(
                {
                    "sample_index": len(self.samples) + 1,
                    "visual_attention_ratio": round(float(ratio), 6),
                    "raw_visual_attention_share": round(float(raw_share), 6),
                    "attention_shape": list(attention.shape),
                    "query_length": int(attention.shape[-2]),
                    "key_length": int(attention.shape[-1]),
                    "capture_kind": "prefill" if attention.shape[-2] > 1 else "decode",
                }
            )
            del final_query_attention, image_mass, non_image_mass, image_mean, non_image_mean, img_attn, img_attn_norm, attention
        finally:
            if self._capture_active and self.previous_impl is not None:
                module.config._attn_implementation = self.previous_impl
                self.restored_impl = self.previous_impl
                self.previous_impl = None
            self._capture_active = False

    @staticmethod
    def _infer_query_length(inputs: tuple[Any, ...], kwargs: Optional[dict[str, Any]] = None) -> Optional[int]:
        if kwargs is not None:
            hidden_states = kwargs.get("hidden_states")
            if torch.is_tensor(hidden_states) and hidden_states.ndim >= 2:
                return int(hidden_states.shape[-2])
        for value in inputs:
            if torch.is_tensor(value) and value.ndim >= 2:
                return int(value.shape[-2])
        return None

    def _find_attention_tensor(self, output: Any) -> Optional[torch.Tensor]:
        if torch.is_tensor(output) and output.ndim == 4:
            return output
        if isinstance(output, tuple):
            for item in output:
                if torch.is_tensor(item) and item.ndim == 4:
                    return item
        return None
