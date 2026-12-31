from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor

if os.environ.get("ATTENTION_HARNESS_QWEN_MODEL_FAMILY", "qwen3") == "qwen25":
    from transformers import Qwen2_5_VLForConditionalGeneration as QwenVLForConditionalGeneration
else:
    from transformers import Qwen3VLForConditionalGeneration as QwenVLForConditionalGeneration


THIS_DIR = Path(__file__).resolve().parent


def _load_local_module(module_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base_test = _load_local_module("attention_harness_stream_test", THIS_DIR / "test.py")
monitor_common = _load_local_module("attention_harness_monitor_common", THIS_DIR / "monitor_common.py")

from spaih.dashboard import qwen_spatial_vector_to_grid  # noqa: E402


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

# Distributed workers must not write the same PNG concurrently.
_PROCESS_RANK = os.environ.get("LOCAL_RANK", os.environ.get("RANK"))
_OUTPUT_ROOT = Path(
    os.environ.get("ATTENTION_HARNESS_OUTPUT_DIR", str(THIS_DIR / "outputs"))
).expanduser()
if _PROCESS_RANK is not None:
    _OUTPUT_ROOT = _OUTPUT_ROOT / f"rank_{_PROCESS_RANK}"
OUTPUT_LOG_PATH = _OUTPUT_ROOT / "logicvista_first_monitor_stream_latest.json"
OUTPUT_PLOT_PATH = _OUTPUT_ROOT / "logicvista_first_monitor_stream_latest.png"
MONITOR_REVIEW_PLOT_DIR = _OUTPUT_ROOT / "monitor_review_plots"
MONITOR_REVIEW_HEATMAP_DIR = _OUTPUT_ROOT / "monitor_review_heatmaps"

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


class MonitorQwen3VLAgent:
    def __init__(
        self,
        model_path: str,
        max_new_tokens: int = MONITOR_MAX_NEW_TOKENS,
        device_map: str = "auto",
        dtype: str = "bfloat16",
        attention_backend: str = "flash_attention_2",
        local_files_only: bool | None = None,
        low_cpu_mem_usage: bool = False,
    ) -> None:
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.device_map = device_map
        self.dtype = dtype
        self.attention_backend = attention_backend
        if local_files_only is None:
            local_files_only = Path(model_path).expanduser().is_dir()

        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        t1 = time.perf_counter()
        self.model = QwenVLForConditionalGeneration.from_pretrained(
            model_path,
            dtype=self._resolve_dtype(dtype),
            device_map=device_map,
            attn_implementation=attention_backend,
            trust_remote_code=True,
            local_files_only=local_files_only,
            low_cpu_mem_usage=low_cpu_mem_usage,
        )
        t2 = time.perf_counter()
        print(
            f"[MonitorQwen3VLAgent] load: processor {t1 - t0:.1f}s, "
            f"weights {t2 - t1:.1f}s (local_files_only={local_files_only}, attn={attention_backend})",
            flush=True,
        )
        self.model.config.output_attentions = False
        if getattr(self.model, "generation_config", None) is not None:
            self.model.generation_config.do_sample = False
            for attr in ("temperature", "top_p", "top_k"):
                if hasattr(self.model.generation_config, attr):
                    setattr(self.model.generation_config, attr, None)
        self.model.eval()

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
        image_slots = {
            "<image>": base_test.load_chat_image(image_path),
            "<trend_plot>": (
                base_test.load_chat_image(attention_plot_path)
                if attention_plot_path is not None
                else None
            ),
            "<heatmap>": (
                base_test.load_chat_image(attention_heatmap_path)
                if attention_heatmap_path is not None
                else None
            ),
        }
        user_content = monitor_common.interleave_qwen_prompt_images(prompt, image_slots)
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": MONITOR_SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": user_content,
            },
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                return_dict_in_generate=False,
            )

        generated_tail = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        raw_text = self.processor.batch_decode(
            generated_tail,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        parsed_skill = parse_monitor_skill_selection(raw_text)
        return {
            "messages": messages,
            "raw_text": raw_text,
            "selection_text": parsed_skill["selection_text"],
            "intervention_text": parsed_skill["intervention_text"],
            "skill_name": parsed_skill["skill_name"],
            "skill_argument": parsed_skill["skill_argument"],
            "skill_parse_status": parsed_skill["parse_status"],
            "generated_token_count": int(generated_tail[0].shape[-1]),
        }

    def _resolve_dtype(self, dtype: str) -> torch.dtype | str:
        if dtype == "bfloat16":
            return torch.bfloat16
        if dtype == "float16":
            return torch.float16
        if dtype == "float32":
            return torch.float32
        return dtype


def apply_custom_intervention(
    model: QwenVLForConditionalGeneration,
    processor: AutoProcessor,
    full_input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: Any,
    generation_kwargs: dict[str, Any],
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
        model=model,
        input_ids=full_input_ids,
        attention_mask=attention_mask,
        past_key_values=saved_past_key_values,
        next_sequence_length=intervention_tensor.shape[-1],
        **generation_kwargs,
    )
    return full_input_ids, attention_mask, outputs.past_key_values, outputs.logits[:, -1, :], rendered_text


def stream_with_monitor_insertions(
    model: QwenVLForConditionalGeneration,
    processor: AutoProcessor,
    attention_hook: base_test.LastLayerAttentionHook,
    monitor_agent: MonitorQwen3VLAgent,
    image_path: str,
    question: str,
) -> dict[str, Any]:
    messages = base_test.build_messages(image_path=image_path, question=question)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    raw_grid = inputs.get("image_grid_thw")
    image_grid_thw = raw_grid[0].detach().cpu().tolist() if raw_grid is not None else None
    merge_size = int(getattr(getattr(processor, "image_processor", None), "merge_size", 2))

    inputs = inputs.to(model.device)
    attention_hook.reset(inputs.input_ids)
    generation_kwargs = {
        key: value
        for key, value in inputs.items()
        if key not in {"input_ids", "attention_mask"}
    }

    full_input_ids = inputs.input_ids
    attention_mask = inputs.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(full_input_ids, device=full_input_ids.device)
    eos_token_ids = base_test.normalize_eos_token_ids(processor.tokenizer, model)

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

    with torch.inference_mode():
        outputs = model(**inputs, use_cache=True, return_dict=True)
        past_key_values = outputs.past_key_values
        next_token_logits = outputs.logits[:, -1, :]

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

            next_token_tensor = next_token[:, None]
            full_input_ids = torch.cat([full_input_ids, next_token_tensor], dim=-1)
            attention_mask = base_test.extend_attention_mask(attention_mask, 1)
            prev_sample_len = len(attention_hook.samples)
            outputs = base_test.forward_with_cache(
                model=model,
                input_ids=full_input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                next_sequence_length=1,
                **generation_kwargs,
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
                spatial_grid = qwen_spatial_vector_to_grid(
                    step_spatial_vec,
                    image_grid_thw=image_grid_thw,
                    merge_size=merge_size,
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
                generation_kwargs=generation_kwargs,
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
        "input_token_count": int(inputs.input_ids.shape[-1]),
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

    main_model = QwenVLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    main_model.config.output_attentions = False
    main_model.eval()
    main_processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    attention_hook = base_test.LastLayerAttentionHook(
        main_model,
        image_token_id=main_model.config.image_token_id,
    )
    attention_hook.register()
    monitor_agent = MonitorQwen3VLAgent(MONITOR_MODEL_PATH)

    try:
        print(f"image={image_path}")
        print(f"question={question}")
        print(f"gold_answer={answer}")
        print("\n===== STREAMED REASONING WITH MONITOR =====")
        result = stream_with_monitor_insertions(
            model=main_model,
            processor=main_processor,
            attention_hook=attention_hook,
            monitor_agent=monitor_agent,
            image_path=image_path,
            question=question,
        )
        print("\n===== FINAL TRANSCRIPT =====")
        print(result["final_text"])

        log_path = base_test.save_run_log(
            {
                "model_path": MODEL_PATH,
                "monitor_model_path": MONITOR_MODEL_PATH,
                "image_ref": image_path,
                "question": question,
                "gold_answer": answer,
                "max_steps": MAX_STEPS,
                "max_new_tokens": MAX_NEW_TOKENS,
                "monitor_max_new_tokens": MONITOR_MAX_NEW_TOKENS,
                "max_monitor_interventions": MAX_MONITOR_INTERVENTIONS,
                "intervention_cooldown_tokens": INTERVENTION_COOLDOWN_TOKENS,
                "generation_result": result,
            },
            output_path=OUTPUT_LOG_PATH,
        )
        plot_path = base_test.plot_attention_trace(result, output_path=OUTPUT_PLOT_PATH)
        print(f"\nlog_saved_to={log_path}")
        print(f"plot_saved_to={plot_path}")
    finally:
        attention_hook.remove()


if __name__ == "__main__":
    main()
