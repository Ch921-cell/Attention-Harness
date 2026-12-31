"""Base streaming-with-insertions test for Qwen3-VL.

Provides primitives reused by ``test_monitor_agent.py``:
- chat-template prompt building
- streaming generation with KV-cache-friendly forward passes
- attention-hook integration via ``spaih.attention.LastLayerAttentionHook``

The standalone ``main()`` is kept for local sanity-checks only. When this
module is imported by ``test_monitor_agent.py``, only the helper functions
and constants are used.

Optional defaults ``MODEL_PATH`` / ``LOGICVISTA_TSV`` are only consulted when
running ``test.main()`` directly. Override via environment variables
``ATTENTION_HARNESS_MODEL_PATH`` / ``ATTENTION_HARNESS_LOGICVISTA_TSV`` if you
want to run the local smoke test on a new server.
"""
from __future__ import annotations

import base64
import csv
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from PIL import Image
from transformers import AutoProcessor

if os.environ.get("ATTENTION_HARNESS_QWEN_MODEL_FAMILY", "qwen3") == "qwen25":
    from transformers import Qwen2_5_VLForConditionalGeneration as QwenVLForConditionalGeneration
else:
    from transformers import Qwen3VLForConditionalGeneration as QwenVLForConditionalGeneration


def _resolve_spaih_src() -> Path:
    """Return the directory that contains the ``spaih`` package.

    Deployment layout expected (sibling to ``framework/``):
        <root>/framework/test.py     <-- this file
        <root>/spaih/src/spaih/attention.py
    """
    env_root = os.environ.get("ATTENTION_HARNESS_ROOT")
    if env_root:
        candidate = Path(env_root).expanduser().resolve() / "spaih" / "src"
        if candidate.is_dir():
            return candidate

    here = Path(__file__).resolve()
    # Walk up looking for a sibling ``spaih/src`` directory.
    for parent in (here.parents[1], here.parent):
        candidate = parent / "spaih" / "src"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate ``spaih/src`` next to ``framework``. "
        "Set ATTENTION_HARNESS_ROOT to the repository root."
    )


_SPAIH_SRC = _resolve_spaih_src()
if str(_SPAIH_SRC) not in sys.path:
    sys.path.append(str(_SPAIH_SRC))

from spaih.attention import LastLayerAttentionHook  # noqa: E402


# Optional defaults for the local smoke test (``python test.py``).
# VLMEvalKit / monitor-agent flows pass an explicit ``model_path``, so these
# defaults are not required for production use.
MODEL_PATH = os.environ.get("ATTENTION_HARNESS_MODEL_PATH", "Qwen/Qwen3-VL-4B-Instruct")
LOGICVISTA_TSV = os.environ.get("ATTENTION_HARNESS_LOGICVISTA_TSV", "")

_THIS_DIR = Path(__file__).resolve().parent
_OUTPUT_ROOT = Path(
    os.environ.get("ATTENTION_HARNESS_OUTPUT_DIR", str(_THIS_DIR / "outputs"))
).expanduser()
OUTPUT_LOG_PATH = _OUTPUT_ROOT / "logicvista_first_stream_attention_latest.json"
OUTPUT_PLOT_PATH = _OUTPUT_ROOT / "logicvista_first_stream_attention_latest.png"

MAX_STEPS = 4
MAX_NEW_TOKENS = 512
MIN_TOKENS_BEFORE_INTERVENTION = 48
MIN_CHARS_BEFORE_INTERVENTION = 120
MIN_SENTENCES_BEFORE_INTERVENTION = 2
FORCE_INTERVENTION_TOKENS = 128
INTERVENTION_TEMPLATE = (
    "\n[Intervention {step_id}: continue from the current state; "
    "use the image and previous reasoning; do not restart or repeat]\n"
    "Step {step_id}: "
)

SYSTEM_PROMPT = """You are solving a visual reasoning problem in a natural, stepwise way.

Write grounded reasoning updates that move the solution forward and stay tied to visible evidence.
Each step should contain a concrete visual check and a short inference from that check.
Prefer slightly longer, more explicit steps over very short answers.
Avoid repeating the full problem or re-describing the entire image, but do name the specific cells, objects, or relations you are checking.
If the previous step was slightly off, you may refine it briefly instead of over-correcting.
You may receive inline intervention text inside the same assistant response.
When that happens, treat it as part of the current context and continue from there without restarting.
Delay the final answer until you have compared the key candidate options or verified the decisive visual rule.
"""

PROMPT_TEMPLATE = """You are solving a visual reasoning problem step by step.

Image: <image>
Question:
{question}

Your task:
Start from Step 1 and continue the reasoning naturally.
Do not restart the solution.
Do not repeat earlier reasoning verbatim.
In each step, do both of the following:
1. Mention at least one specific visual observation from the grid or the answer options.
2. State what that observation implies for the pattern or candidate elimination.

Prefer multi-sentence steps rather than one very short sentence.
Do not jump to the final answer as soon as you see a plausible pattern.
Before giving the final answer, verify the rule against other rows/columns or compare the remaining candidate options explicitly.

Output format to begin with:
Step 1: <grounded reasoning update with explicit visual evidence>

If the solution is complete, output:
Final Answer: <answer>
"""


def load_logicvista_first_sample(tsv_path: str | None = None) -> tuple[str, str, str]:
    path = tsv_path or LOGICVISTA_TSV
    if not path:
        raise FileNotFoundError(
            "LogicVista TSV path is empty. Set ATTENTION_HARNESS_LOGICVISTA_TSV or pass tsv_path."
        )
    with Path(path).open("r", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle, delimiter="\t"))

    image_bytes = base64.b64decode(row["image"])
    tmp = tempfile.NamedTemporaryFile(suffix=".png", prefix="logicvista_ah_", delete=False)
    try:
        tmp.write(image_bytes)
        tmp.flush()
    finally:
        tmp.close()

    image_path = tmp.name
    question = row["question"].strip()
    answer = row["answer"].strip()
    return image_path, question, answer


def load_chat_image(image: Any) -> Any:
    """Load local file paths into PIL images to avoid torchvision path decoding."""
    if isinstance(image, str) and os.path.isfile(image):
        with Image.open(image) as img:
            return img.convert("RGB").copy()
    return image


def build_messages(image_path: str, question: str) -> list[dict[str, Any]]:
    prompt = PROMPT_TEMPLATE.format(question=question)
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": load_chat_image(image_path)},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def build_intervention_text(step_id: int) -> str:
    return INTERVENTION_TEMPLATE.format(step_id=step_id)


def current_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def build_token_attention_trace(
    processor: AutoProcessor,
    generated_token_ids: list[int],
    attention_samples: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    tokens = processor.tokenizer.convert_ids_to_tokens(generated_token_ids)
    aligned: list[dict[str, Any]] = []
    decode_samples = [sample for sample in attention_samples if sample.get("capture_kind") == "decode"]

    for token_index, token_id in enumerate(generated_token_ids):
        sample = decode_samples[token_index] if token_index < len(decode_samples) else None
        aligned.append(
            {
                "token_index": token_index,
                "token_id": int(token_id),
                "token_text": tokens[token_index] if token_index < len(tokens) else "",
                "visual_attention_ratio": sample.get("visual_attention_ratio") if sample else None,
                "attention_shape": sample.get("attention_shape") if sample else None,
                "capture_kind": sample.get("capture_kind") if sample else None,
                "sample_index": sample.get("sample_index") if sample else None,
            }
        )
    return aligned


def normalize_eos_token_ids(tokenizer: Any, model: QwenVLForConditionalGeneration) -> set[int]:
    eos_token_ids: set[int] = set()

    generation_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(generation_eos, int):
        eos_token_ids.add(generation_eos)
    elif generation_eos:
        eos_token_ids.update(int(token_id) for token_id in generation_eos)

    tokenizer_eos = getattr(tokenizer, "eos_token_id", None)
    if tokenizer_eos is not None:
        eos_token_ids.add(int(tokenizer_eos))

    return eos_token_ids


def render_incremental_text(
    processor: AutoProcessor,
    transcript_token_ids: list[int],
    rendered_text: str,
) -> str:
    text = processor.tokenizer.decode(
        transcript_token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    delta = text[len(rendered_text) :] if text.startswith(rendered_text) else text
    if delta:
        print(delta, end="", flush=True)
    return text


def count_completed_sentences(text: str) -> int:
    return sum(text.count(mark) for mark in (".", "。", "!", "！", "?", "？"))


def should_intervene(segment_text: str, segment_token_count: int) -> bool:
    stripped = segment_text.strip()
    if not stripped:
        return False
    if not stripped.endswith((".", "。", "!", "！", "?", "？")):
        return False

    sentence_count = count_completed_sentences(stripped)
    if segment_token_count >= FORCE_INTERVENTION_TOKENS and len(stripped) >= MIN_CHARS_BEFORE_INTERVENTION:
        return True

    return (
        segment_token_count >= MIN_TOKENS_BEFORE_INTERVENTION
        and len(stripped) >= MIN_CHARS_BEFORE_INTERVENTION
        and sentence_count >= MIN_SENTENCES_BEFORE_INTERVENTION
    )


def extend_attention_mask(
    attention_mask: torch.Tensor,
    token_count: int,
) -> torch.Tensor:
    extension = torch.ones(
        (attention_mask.shape[0], token_count),
        device=attention_mask.device,
        dtype=attention_mask.dtype,
    )
    return torch.cat([attention_mask, extension], dim=-1)


def get_past_length(past_key_values: Any) -> int:
    if past_key_values is None:
        return 0
    if isinstance(past_key_values, tuple):
        return int(past_key_values[0][0].shape[2])
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    raise TypeError(f"Unsupported past_key_values type: {type(past_key_values)!r}")


def build_cache_position(
    past_key_values: Any,
    token_count: int,
    device: torch.device,
) -> torch.Tensor:
    past_length = get_past_length(past_key_values)
    return torch.arange(
        past_length,
        past_length + token_count,
        device=device,
        dtype=torch.long,
    )


def forward_with_cache(
    model: QwenVLForConditionalGeneration,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: Any,
    next_sequence_length: int,
    **generation_kwargs: Any,
) -> Any:
    model_kwargs = dict(generation_kwargs)
    model_kwargs["past_key_values"] = past_key_values
    model_kwargs["attention_mask"] = attention_mask

    position_ids = model_kwargs.get("position_ids")
    if position_ids is None and hasattr(model, "_prepare_position_ids_for_generation"):
        try:
            position_ids = model._prepare_position_ids_for_generation(input_ids, model_kwargs)
        except Exception:
            position_ids = None
    if position_ids is not None:
        model_kwargs["position_ids"] = position_ids

    model_inputs = model.prepare_inputs_for_generation(
        input_ids=input_ids,
        next_sequence_length=next_sequence_length,
        is_first_iteration=False,
        **model_kwargs,
    )
    return model(**model_inputs, return_dict=True)


def apply_intervention(
    model: QwenVLForConditionalGeneration,
    processor: AutoProcessor,
    full_input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: Any,
    generation_kwargs: dict[str, Any],
    transcript_token_ids: list[int],
    rendered_text: str,
    step_id: int,
) -> tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor, str]:
    saved_input_ids = full_input_ids.clone()
    saved_past_key_values = past_key_values

    intervention_text = build_intervention_text(step_id)
    intervention_ids = processor.tokenizer.encode(
        intervention_text,
        add_special_tokens=False,
    )
    if not intervention_ids:
        raise ValueError("Intervention text produced no tokens.")

    intervention_tensor = torch.tensor(
        [intervention_ids],
        device=full_input_ids.device,
        dtype=full_input_ids.dtype,
    )
    full_input_ids = torch.cat([saved_input_ids, intervention_tensor], dim=-1)
    attention_mask = extend_attention_mask(attention_mask, intervention_tensor.shape[-1])

    transcript_token_ids.extend(int(token_id) for token_id in intervention_ids)
    rendered_text = render_incremental_text(processor, transcript_token_ids, rendered_text)
    intervention_cache_position = build_cache_position(
        past_key_values=saved_past_key_values,
        token_count=intervention_tensor.shape[-1],
        device=full_input_ids.device,
    )

    outputs = forward_with_cache(
        model=model,
        input_ids=full_input_ids,
        attention_mask=attention_mask,
        past_key_values=saved_past_key_values,
        next_sequence_length=intervention_tensor.shape[-1],
        **generation_kwargs,
    )
    return full_input_ids, attention_mask, outputs.past_key_values, outputs.logits[:, -1, :], rendered_text


def save_run_log(payload: dict[str, Any], output_path: str | Path = OUTPUT_LOG_PATH) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return destination


def plot_attention_trace(
    result: dict[str, Any],
    output_path: str | Path = OUTPUT_PLOT_PATH,
) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    token_trace = result.get("token_attention_trace", [])
    x_values: list[int] = []
    y_values: list[float] = []
    for item in token_trace:
        ratio = item.get("visual_attention_ratio")
        if ratio is None:
            continue
        x_values.append(int(item["token_index"]))
        y_values.append(float(ratio))

    fig, ax = plt.subplots(figsize=(14, 5))
    if x_values:
        ax.plot(x_values, y_values, color="#1f77b4", linewidth=1.5, label="Visual Attention Ratio")
    else:
        ax.plot([], [], color="#1f77b4", linewidth=1.5, label="Visual Attention Ratio")

    intervention_events = result.get("intervention_events", [])
    for event in intervention_events:
        x_pos = int(event["generated_token_count_before_intervention"]) - 1
        ax.axvline(x=x_pos, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.85)
        ax.text(
            x_pos,
            0.98,
            f"Intervention {event['intervention_index']}",
            rotation=90,
            color="#d62728",
            ha="right",
            va="top",
            transform=ax.get_xaxis_transform(),
            fontsize=9,
        )

    ax.set_title("Per-Token Visual Attention Ratio")
    ax.set_xlabel("Generated Token Index")
    ax.set_ylabel("Visual Attention Ratio")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return destination


def stream_with_insertions(
    model: QwenVLForConditionalGeneration,
    processor: AutoProcessor,
    attention_hook: LastLayerAttentionHook,
    image_path: str,
    question: str,
) -> dict[str, Any]:
    messages = build_messages(image_path=image_path, question=question)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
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
    eos_token_ids = normalize_eos_token_ids(processor.tokenizer, model)

    transcript_token_ids: list[int] = []
    generated_token_ids: list[int] = []
    rendered_text = ""
    model_generated_tokens = 0
    intervention_count = 0
    segment_generated_tokens = 0
    segment_text_start = 0
    max_total_new_tokens = MAX_STEPS * MAX_NEW_TOKENS
    intervention_events: list[dict[str, Any]] = []

    with torch.inference_mode():
        outputs = model(**inputs, use_cache=True, return_dict=True)
        past_key_values = outputs.past_key_values
        next_token_logits = outputs.logits[:, -1, :]

        while model_generated_tokens < max_total_new_tokens:
            next_token = torch.argmax(next_token_logits, dim=-1)
            next_token_id = int(next_token.item())
            if next_token_id in eos_token_ids:
                break

            transcript_token_ids.append(next_token_id)
            generated_token_ids.append(next_token_id)
            rendered_text = render_incremental_text(processor, transcript_token_ids, rendered_text)
            model_generated_tokens += 1
            segment_generated_tokens += 1

            next_token_tensor = next_token[:, None]
            full_input_ids = torch.cat([full_input_ids, next_token_tensor], dim=-1)
            attention_mask = extend_attention_mask(attention_mask, 1)
            next_cache_position = build_cache_position(
                past_key_values=past_key_values,
                token_count=1,
                device=full_input_ids.device,
            )
            outputs = forward_with_cache(
                model=model,
                input_ids=full_input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                next_sequence_length=1,
                **generation_kwargs,
            )
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]

            if "Final Answer:" in rendered_text:
                continue

            current_segment_text = rendered_text[segment_text_start:]
            if intervention_count >= MAX_STEPS - 1 or not should_intervene(
                current_segment_text,
                segment_generated_tokens,
            ):
                continue

            intervention_count += 1
            intervention_text = build_intervention_text(intervention_count + 1)
            intervention_events.append(
                {
                    "intervention_index": intervention_count,
                    "step_id": intervention_count + 1,
                    "transcript_char_offset": len(rendered_text),
                    "generated_token_count_before_intervention": model_generated_tokens,
                    "segment_generated_tokens": segment_generated_tokens,
                    "intervention_text": intervention_text,
                    "current_reasoning_text": rendered_text,
                    "timestamp": current_timestamp(),
                }
            )
            full_input_ids, attention_mask, past_key_values, next_token_logits, rendered_text = apply_intervention(
                model=model,
                processor=processor,
                full_input_ids=full_input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                generation_kwargs=generation_kwargs,
                transcript_token_ids=transcript_token_ids,
                rendered_text=rendered_text,
                step_id=intervention_count + 1,
            )
            segment_generated_tokens = 0
            segment_text_start = len(rendered_text)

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
        "visual_attention_ratio": attention_hook.latest_ratio(default=0.0),
        "attention_hook_layer": attention_hook.layer_name,
        "attention_shape": attention_hook.last_shape,
        "attention_samples": len(attention_hook.ratios),
        "attention_restored_impl": attention_hook.restored_impl,
        "attention_ratio_trace": attention_hook.ratio_trace(),
        "attention_sample_trace": attention_samples,
        "token_attention_trace": build_token_attention_trace(
            processor=processor,
            generated_token_ids=generated_token_ids,
            attention_samples=attention_samples,
        ),
    }


def main() -> None:
    image_path, question, answer = load_logicvista_first_sample()

    model = QwenVLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
        trust_remote_code=True,
        local_files_only=Path(MODEL_PATH).expanduser().is_dir(),
    )
    model.config.output_attentions = False
    model.eval()
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        local_files_only=Path(MODEL_PATH).expanduser().is_dir(),
    )
    attention_hook = LastLayerAttentionHook(
        model,
        image_token_id=model.config.image_token_id,
    )
    attention_hook.register()

    try:
        print(f"image={image_path}")
        print(f"question={question}")
        print(f"gold_answer={answer}")
        print("\n===== STREAMED REASONING =====")
        result = stream_with_insertions(
            model=model,
            processor=processor,
            attention_hook=attention_hook,
            image_path=image_path,
            question=question,
        )
        print("\n===== FINAL TRANSCRIPT =====")
        print(result["final_text"])

        log_path = save_run_log(
            {
                "model_path": MODEL_PATH,
                "image_ref": image_path,
                "question": question,
                "gold_answer": answer,
                "max_steps": MAX_STEPS,
                "max_new_tokens": MAX_NEW_TOKENS,
                "generation_result": result,
            }
        )
        plot_path = plot_attention_trace(result)
        print(f"\nlog_saved_to={log_path}")
        print(f"plot_saved_to={plot_path}")
    finally:
        attention_hook.remove()


if __name__ == "__main__":
    main()
