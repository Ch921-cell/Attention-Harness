from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer, PreTrainedModel


THIS_DIR = Path(__file__).resolve().parent


def _load_local_module(module_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base_test = _load_local_module("attention_harness_stream_test_internvl", THIS_DIR / "test_internvl.py")
monitor_common = _load_local_module("attention_harness_monitor_common", THIS_DIR / "monitor_common.py")

from spaih.dashboard import internvl_spatial_vector_to_grid  # noqa: E402


MODEL_PATH = base_test.MODEL_PATH
MONITOR_MODEL_PATH = os.environ.get("ATTENTION_HARNESS_MONITOR_MODEL_PATH", MODEL_PATH)
MAX_STEPS = base_test.MAX_STEPS
MAX_NEW_TOKENS = base_test.MAX_NEW_TOKENS
MAX_TOTAL_NEW_TOKENS = int(
    os.environ.get("ATTENTION_HARNESS_MAX_TOTAL_TOKENS", str(MAX_STEPS * MAX_NEW_TOKENS))
)
MONITOR_MAX_NEW_TOKENS = monitor_common.MONITOR_MAX_NEW_TOKENS
ATTENTION_SUMMARY_WINDOW = monitor_common.ATTENTION_SUMMARY_WINDOW
MONITOR_MIN_TOKENS_BEFORE_REVIEW = monitor_common.MONITOR_MIN_TOKENS_BEFORE_REVIEW
MONITOR_MIN_CHARS_BEFORE_REVIEW = monitor_common.MONITOR_MIN_CHARS_BEFORE_REVIEW
MONITOR_MIN_SENTENCES_BEFORE_REVIEW = monitor_common.MONITOR_MIN_SENTENCES_BEFORE_REVIEW
FORCE_MONITOR_REVIEW_TOKENS = monitor_common.FORCE_MONITOR_REVIEW_TOKENS
MAX_MONITOR_INTERVENTIONS = monitor_common.MAX_MONITOR_INTERVENTIONS
INTERVENTION_COOLDOWN_TOKENS = monitor_common.INTERVENTION_COOLDOWN_TOKENS
INTERVENTION_REPEAT_SIMILARITY = monitor_common.INTERVENTION_REPEAT_SIMILARITY
CONSECUTIVE_SAME_SKILL_SIMILARITY = monitor_common.CONSECUTIVE_SAME_SKILL_SIMILARITY
MONITOR_SKILL_LIBRARY = monitor_common.MONITOR_SKILL_LIBRARY
SKILL_ARGUMENT_LIMITS = monitor_common.SKILL_ARGUMENT_LIMITS
MONITOR_SYSTEM_PROMPT = monitor_common.MONITOR_SYSTEM_PROMPT
MONITOR_PROMPT_TEMPLATE = monitor_common.MONITOR_PROMPT_TEMPLATE
MONITOR_INSERTION_TEMPLATE = monitor_common.MONITOR_INSERTION_TEMPLATE

_PROCESS_RANK = os.environ.get("LOCAL_RANK", os.environ.get("RANK"))
_OUTPUT_ROOT = Path(
    os.environ.get(
        "ATTENTION_HARNESS_MONITOR_OUTPUT_DIR",
        os.environ.get("ATTENTION_HARNESS_OUTPUT_DIR", str(THIS_DIR / "outputs")),
    )
).expanduser()
if _PROCESS_RANK is not None:
    _OUTPUT_ROOT = _OUTPUT_ROOT / f"rank_{_PROCESS_RANK}"
OUTPUT_LOG_PATH = Path(
    os.environ.get(
        "ATTENTION_HARNESS_MONITOR_LOG_PATH",
        str(_OUTPUT_ROOT / "logicvista_first_monitor_stream_latest_internvl.json"),
    )
)
OUTPUT_PLOT_PATH = Path(
    os.environ.get(
        "ATTENTION_HARNESS_MONITOR_PLOT_PATH",
        str(_OUTPUT_ROOT / "logicvista_first_monitor_stream_latest_internvl.png"),
    )
)
MONITOR_REVIEW_PLOT_DIR = Path(
    os.environ.get(
        "ATTENTION_HARNESS_MONITOR_REVIEW_PLOT_DIR",
        str(_OUTPUT_ROOT / "monitor_review_plots_internvl"),
    )
)
MONITOR_REVIEW_HEATMAP_DIR = Path(
    os.environ.get(
        "ATTENTION_HARNESS_MONITOR_REVIEW_HEATMAP_DIR",
        str(_OUTPUT_ROOT / "monitor_review_heatmaps_internvl"),
    )
)

current_timestamp = monitor_common.current_timestamp
compute_next_step_id = monitor_common.compute_next_step_id
build_monitor_insertion_text = monitor_common.build_monitor_insertion_text
truncate_skill_argument = monitor_common.truncate_skill_argument
render_skill_intervention = monitor_common.render_skill_intervention
parse_monitor_skill_selection = monitor_common.parse_monitor_skill_selection
summarize_attention_context = monitor_common.summarize_attention_context
detect_repeated_intervention = monitor_common.detect_repeated_intervention
detect_reasoning_stall = monitor_common.detect_reasoning_stall
should_request_monitor_review = monitor_common.should_request_monitor_review


def save_monitor_attention_review_plot(
    ratios: list[float],
    decision_index: int,
    output_dir: str | Path = MONITOR_REVIEW_PLOT_DIR,
) -> Path | None:
    return monitor_common.save_monitor_attention_review_plot(
        ratios=ratios,
        decision_index=decision_index,
        output_dir=output_dir,
    )


def save_monitor_attention_heatmap(
    image_path: str | Path,
    spatial_grid: Any,
    decision_index: int,
    output_dir: str | Path = MONITOR_REVIEW_HEATMAP_DIR,
) -> Path | None:
    return monitor_common.save_monitor_attention_heatmap(
        image_path=image_path,
        spatial_grid=spatial_grid,
        decision_index=decision_index,
        output_dir=output_dir,
    )


class MonitorInternVLAgent:
    def __init__(
        self,
        model_path: str,
        max_new_tokens: int = MONITOR_MAX_NEW_TOKENS,
        device_map: str = "auto",
        dtype: str = "bfloat16",
        local_files_only: bool | None = None,
        low_cpu_mem_usage: bool = False,
    ) -> None:
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.device_map = device_map
        self.dtype = dtype
        if local_files_only is None:
            local_files_only = Path(model_path).expanduser().is_dir()
        self.local_files_only = local_files_only

        t0 = time.perf_counter()
        base_test._resolve_local_module_cache(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
            local_files_only=local_files_only,
        )
        t1 = time.perf_counter()
        monitor_device_map = device_map
        # InternVL's custom PreTrainedModel does not expose the newer
        # `all_tied_weights_keys` attribute expected by Accelerate's automatic
        # device-map inference.
        if device_map == "auto" and torch.cuda.is_available():
            monitor_device_map = {"": torch.cuda.current_device()}
        if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
            def _get_all_tied_weights_keys(model: PreTrainedModel) -> dict[str, str]:
                cached = getattr(model, "_all_tied_weights_keys", None)
                if cached is not None:
                    return cached
                return getattr(model, "_tied_weights_keys", {}) or {}

            def _set_all_tied_weights_keys(
                model: PreTrainedModel, value: dict[str, str]
            ) -> None:
                model._all_tied_weights_keys = value

            PreTrainedModel.all_tied_weights_keys = property(  # type: ignore[attr-defined]
                _get_all_tied_weights_keys,
                _set_all_tied_weights_keys,
            )
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=base_test._resolve_dtype(dtype),
            trust_remote_code=True,
            low_cpu_mem_usage=low_cpu_mem_usage,
            device_map=monitor_device_map,
            local_files_only=local_files_only,
        ).eval()
        t2 = time.perf_counter()
        print(
            f"[MonitorInternVLAgent] load: tokenizer {t1 - t0:.1f}s, "
            f"weights {t2 - t1:.1f}s (local_files_only={local_files_only})",
            flush=True,
        )

    def suggest_intervention(
        self,
        image_path: str,
        question: str,
        current_reasoning: str,
        review_index: int,
        candidate_step_id: int,
        previous_interventions: list[str],
        attention_context: dict[str, Any],
        attention_plot_path: str | None,
        attention_heatmap_path: str | None = None,
    ) -> dict[str, Any]:
        del candidate_step_id, attention_context
        prompt = monitor_common.build_monitor_prompt(
            question=question,
            current_reasoning=current_reasoning,
            review_index=review_index,
            previous_interventions=previous_interventions,
        )
        image_paths = [image_path]
        if attention_plot_path is not None:
            image_paths.append(attention_plot_path)
            prompt = prompt.replace("<trend_plot>", "<image>", 1)
        else:
            prompt = prompt.replace("<trend_plot>", "(unavailable)", 1)
        if attention_heatmap_path is not None:
            image_paths.append(attention_heatmap_path)
            prompt = prompt.replace("<heatmap>", "<image>", 1)
        else:
            prompt = prompt.replace("<heatmap>", "(unavailable)", 1)

        pixel_values_list = []
        num_patches_list = []
        device = base_test._model_device(self.model)
        for image_index, current_image_path in enumerate(image_paths):
            pixel_values = base_test.load_image(
                current_image_path,
                max_num=6 if image_index == 0 else 1,
            ).to(
                device=device,
                dtype=torch.bfloat16,
            )
            pixel_values_list.append(pixel_values)
            num_patches_list.append(pixel_values.size(0))
        merged_pixel_values = torch.cat(pixel_values_list, dim=0)

        if hasattr(self.model, "system_message"):
            self.model.system_message = MONITOR_SYSTEM_PROMPT
        generation_config = {
            "do_sample": False,
            "temperature": 0.0,
            "top_p": None,
            "max_new_tokens": self.max_new_tokens,
        }
        raw_text = self.model.chat(
            self.tokenizer,
            pixel_values=merged_pixel_values,
            num_patches_list=num_patches_list,
            question=prompt,
            generation_config=generation_config,
            verbose=False,
        ).strip()
        parsed_skill = parse_monitor_skill_selection(raw_text)
        return {
            "messages": {
                "prompt": prompt,
                "image_paths": image_paths,
                "system_prompt": MONITOR_SYSTEM_PROMPT,
            },
            "raw_text": raw_text,
            "selection_text": parsed_skill["selection_text"],
            "intervention_text": parsed_skill["intervention_text"],
            "skill_name": parsed_skill["skill_name"],
            "skill_argument": parsed_skill["skill_argument"],
            "skill_parse_status": parsed_skill["parse_status"],
            "generated_token_count": len(self.tokenizer.encode(raw_text, add_special_tokens=False)),
        }


MonitorQwen3VLAgent = MonitorInternVLAgent


def apply_custom_intervention(
    model: Any,
    processor: Any,
    full_input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: Any,
    transcript_token_ids: list[int],
    rendered_text: str,
    intervention_text: str,
) -> tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor, str]:
    saved_input_ids = full_input_ids.clone()
    saved_past_key_values = past_key_values

    intervention_ids = processor.tokenizer.encode(
        intervention_text,
        add_special_tokens=False,
    )
    if not intervention_ids:
        raise ValueError("Monitor intervention produced no tokens.")

    intervention_tensor = torch.tensor(
        [intervention_ids],
        device=full_input_ids.device,
        dtype=full_input_ids.dtype,
    )
    full_input_ids = torch.cat([saved_input_ids, intervention_tensor], dim=-1)
    attention_mask = base_test.extend_attention_mask(attention_mask, intervention_tensor.shape[-1])

    transcript_token_ids.extend(int(token_id) for token_id in intervention_ids)
    rendered_text = base_test.render_incremental_text(processor, transcript_token_ids, rendered_text)

    outputs = base_test.forward_with_cache(
        model.language_model,
        input_ids=intervention_tensor,
        attention_mask=attention_mask,
        past_key_values=saved_past_key_values,
        next_sequence_length=intervention_tensor.shape[-1],
    )
    return full_input_ids, attention_mask, outputs.past_key_values, outputs.logits[:, -1, :], rendered_text


def stream_with_monitor_insertions(
    model: Any,
    processor: Any,
    attention_hook: base_test.LastLayerAttentionHook,
    monitor_agent: MonitorInternVLAgent,
    image_path: str,
    question: str,
) -> dict[str, Any]:
    with Image.open(image_path) as raw_img:
        orig_image_size = raw_img.size
    num_image_token = int(getattr(model, "num_image_token", 256))

    pixel_values = base_test.load_image(image_path, max_num=6).to(
        device=base_test._model_device(model),
        dtype=torch.bfloat16,
    )
    num_patches_list = [pixel_values.size(0)]
    query = base_test._build_query(model, question, num_patches_list)
    input_ids, attention_mask, outputs = base_test._prefill(model, processor.tokenizer, pixel_values, query)
    attention_hook.reset(input_ids)

    full_input_ids = input_ids
    transcript_token_ids: list[int] = []
    generated_token_ids: list[int] = []
    rendered_text = ""
    model_generated_tokens = 0
    intervention_count = 0
    segment_generated_tokens = 0
    segment_text_start = 0
    tokens_since_last_intervention = 10**9
    monitor_decision_count = 0
    all_content_ratios: list[float] = []
    all_segment_sample_indices: list[int] = []
    current_step_sample_indices: list[int] = []
    intervention_events: list[dict[str, Any]] = []
    monitor_skip_events: list[dict[str, Any]] = []

    past_key_values = outputs.past_key_values
    next_token_logits = outputs.logits[:, -1, :]
    eos_token_ids = base_test.normalize_eos_token_ids(processor.tokenizer, model)

    with torch.inference_mode():
        while model_generated_tokens < MAX_TOTAL_NEW_TOKENS:
            next_token = torch.argmax(next_token_logits, dim=-1)
            next_token_id = int(next_token.item())
            if next_token_id in eos_token_ids:
                break

            transcript_token_ids.append(next_token_id)
            generated_token_ids.append(next_token_id)
            rendered_text = base_test.render_incremental_text(processor, transcript_token_ids, rendered_text)
            model_generated_tokens += 1
            segment_generated_tokens += 1
            tokens_since_last_intervention += 1

            next_token_tensor = next_token[:, None].to(full_input_ids.device)
            full_input_ids = torch.cat([full_input_ids, next_token_tensor], dim=-1)
            attention_mask = base_test.extend_attention_mask(attention_mask, 1)
            prev_sample_len = len(attention_hook.samples)
            outputs = base_test.forward_with_cache(
                model.language_model,
                input_ids=next_token_tensor,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                next_sequence_length=1,
            )
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]

            current_segment_text = rendered_text[segment_text_start:]
            if len(attention_hook.samples) > prev_sample_len:
                sample_idx = len(attention_hook.samples) - 1
                all_segment_sample_indices.append(sample_idx)
                if monitor_common.is_segment_content_token(current_segment_text):
                    current_step_sample_indices.append(sample_idx)
                    ratio_val = attention_hook.samples[sample_idx].get("visual_attention_ratio")
                    if ratio_val is not None:
                        all_content_ratios.append(float(ratio_val))

            if "Final Answer:" in rendered_text:
                continue

            if intervention_count >= MAX_MONITOR_INTERVENTIONS:
                continue
            should_review, review_context = should_request_monitor_review(
                current_segment_text,
                segment_generated_tokens,
                tokens_since_last_intervention,
            )
            if not should_review:
                continue

            monitor_decision_count += 1
            candidate_step_id = compute_next_step_id(rendered_text, intervention_count)
            attention_context = summarize_attention_context(attention_hook.sample_trace())
            trend_ratios = all_content_ratios or attention_hook.ratio_trace()
            attention_plot_path = save_monitor_attention_review_plot(
                trend_ratios,
                decision_index=monitor_decision_count,
            )
            step_indices = current_step_sample_indices or all_segment_sample_indices
            step_spatial_vec = attention_hook.step_spatial_attention(indices=step_indices)
            attention_heatmap_path = None
            if step_spatial_vec is not None:
                spatial_grid = internvl_spatial_vector_to_grid(
                    step_spatial_vec,
                    orig_size=orig_image_size,
                    num_image_token=num_image_token,
                    max_num=6,
                    use_thumbnail=True,
                )
                attention_heatmap_path = save_monitor_attention_heatmap(
                    image_path=image_path,
                    spatial_grid=spatial_grid,
                    decision_index=monitor_decision_count,
                )

            monitor_result = monitor_agent.suggest_intervention(
                image_path=image_path,
                question=question,
                current_reasoning=rendered_text,
                review_index=monitor_decision_count,
                candidate_step_id=candidate_step_id,
                previous_interventions=[
                    event["monitor_selection_text"]
                    for event in intervention_events
                ],
                attention_context=attention_context,
                attention_plot_path=str(attention_plot_path) if attention_plot_path is not None else None,
                attention_heatmap_path=str(attention_heatmap_path) if attention_heatmap_path is not None else None,
            )
            repeated_intervention = detect_repeated_intervention(
                skill_name=monitor_result["skill_name"],
                skill_argument=monitor_result["skill_argument"],
                intervention_text=monitor_result["intervention_text"],
                selection_text=monitor_result["selection_text"],
                previous_events=intervention_events,
            )

            common_event_fields = {
                "monitor_decision_index": monitor_decision_count,
                "review_index": monitor_decision_count,
                "transcript_char_offset": len(rendered_text),
                "segment_generated_tokens": segment_generated_tokens,
                "monitor_raw_text": monitor_result["raw_text"],
                "monitor_selection_text": monitor_result["selection_text"],
                "monitor_intervention_text": monitor_result["intervention_text"],
                "monitor_skill_name": monitor_result["skill_name"],
                "monitor_skill_argument": monitor_result["skill_argument"],
                "monitor_skill_parse_status": monitor_result["skill_parse_status"],
                "monitor_generated_token_count": monitor_result["generated_token_count"],
                "attention_context": attention_context,
                "attention_plot_path": str(attention_plot_path) if attention_plot_path is not None else None,
                "attention_heatmap_path": str(attention_heatmap_path) if attention_heatmap_path is not None else None,
                "review_context": review_context,
                "current_reasoning_text": rendered_text,
                "monitor_messages": monitor_result["messages"],
                "timestamp": current_timestamp(),
            }

            if repeated_intervention["is_repeat"]:
                monitor_skip_events.append(
                    {
                        **common_event_fields,
                        "candidate_step_id": candidate_step_id,
                        "generated_token_count_at_skip": model_generated_tokens,
                        "skip_reason": "repeated_intervention",
                        "repeat_context": repeated_intervention,
                    }
                )
                segment_generated_tokens = 0
                segment_text_start = len(rendered_text)
                all_segment_sample_indices = []
                current_step_sample_indices = []
                continue

            if monitor_result["intervention_text"] == "NO_INTERVENTION":
                monitor_skip_events.append(
                    {
                        **common_event_fields,
                        "candidate_step_id": candidate_step_id,
                        "generated_token_count_at_skip": model_generated_tokens,
                        "skip_reason": "monitor_declined",
                    }
                )
                segment_generated_tokens = 0
                segment_text_start = len(rendered_text)
                all_segment_sample_indices = []
                current_step_sample_indices = []
                continue

            intervention_count += 1
            intervention_text = build_monitor_insertion_text(
                step_id=candidate_step_id,
                intervention_text=monitor_result["intervention_text"],
                skill_name=monitor_result["skill_name"],
            )
            intervention_events.append(
                {
                    **common_event_fields,
                    "intervention_index": intervention_count,
                    "step_id": candidate_step_id,
                    "generated_token_count_before_intervention": model_generated_tokens,
                    "inserted_intervention_text": intervention_text,
                }
            )
            full_input_ids, attention_mask, past_key_values, next_token_logits, rendered_text = apply_custom_intervention(
                model=model,
                processor=processor,
                full_input_ids=full_input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                transcript_token_ids=transcript_token_ids,
                rendered_text=rendered_text,
                intervention_text=intervention_text,
            )
            segment_generated_tokens = 0
            segment_text_start = len(rendered_text)
            all_segment_sample_indices = []
            current_step_sample_indices = []
            tokens_since_last_intervention = 0

    print()
    final_text = processor.tokenizer.decode(
        transcript_token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()
    attention_samples = attention_hook.sample_trace()
    return {
        "final_text": final_text,
        "generated_text": processor.tokenizer.decode(
            generated_token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip(),
        "transcript_token_ids": [int(token_id) for token_id in transcript_token_ids],
        "generated_token_ids": [int(token_id) for token_id in generated_token_ids],
        "input_token_count": int(input_ids.shape[-1]),
        "generated_token_count": len(generated_token_ids),
        "transcript_token_count": len(transcript_token_ids),
        "intervention_count": intervention_count,
        "intervention_events": intervention_events,
        "monitor_skip_count": len(monitor_skip_events),
        "monitor_skip_events": monitor_skip_events,
        "visual_attention_ratio": attention_hook.latest_ratio(default=0.0),
        "attention_hook_layer": attention_hook.layer_name,
        "attention_shape": attention_hook.last_shape,
        "attention_samples": len(attention_hook.ratios),
        "attention_restored_impl": attention_hook.restored_impl,
        "attention_ratio_trace": attention_hook.ratio_trace(),
        "attention_sample_trace": attention_samples,
        "token_attention_trace": base_test.build_token_attention_trace(
            processor=processor,
            generated_token_ids=generated_token_ids,
            attention_samples=attention_samples,
        ),
    }


def main() -> None:
    image_path, question, answer = base_test.load_logicvista_first_sample()
    local_files_only = Path(MODEL_PATH).expanduser().is_dir()
    base_test._resolve_local_module_cache(MODEL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        use_fast=False,
        local_files_only=local_files_only,
    )
    main_model = AutoModel.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto",
        local_files_only=local_files_only,
    ).eval()
    attention_hook = base_test.LastLayerAttentionHook(
        main_model,
        image_token_id=tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>"),
        capture_impl="eager",
    )
    monitor_agent = MonitorInternVLAgent(
        MONITOR_MODEL_PATH,
        max_new_tokens=MONITOR_MAX_NEW_TOKENS,
        device_map="auto",
        dtype="bfloat16",
        local_files_only=Path(MONITOR_MODEL_PATH).expanduser().is_dir(),
        low_cpu_mem_usage=True,
    )
    attention_hook.register()
    try:
        result = stream_with_monitor_insertions(
            model=main_model,
            processor=base_test.TokenizerAdapter(tokenizer),
            attention_hook=attention_hook,
            monitor_agent=monitor_agent,
            image_path=image_path,
            question=question,
        )
        print("\n===== FINAL TRANSCRIPT =====")
        print((result.get("final_text") or "").strip())
        base_test.save_run_log(result, output_path=OUTPUT_LOG_PATH)
        base_test.plot_attention_trace(result, output_path=OUTPUT_PLOT_PATH)
        print(f"gold={answer}")
    finally:
        attention_hook.remove()


if __name__ == "__main__":
    main()
