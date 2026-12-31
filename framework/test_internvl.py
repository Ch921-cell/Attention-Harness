"""Base streaming-with-insertions test for InternVL3.5."""
from __future__ import annotations

import base64
import csv
import inspect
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
from transformers import AutoModel, AutoTokenizer


def _resolve_spaih_src() -> Path:
    env_root = os.environ.get("ATTENTION_HARNESS_ROOT")
    if env_root:
        candidate = Path(env_root).expanduser().resolve() / "spaih" / "src"
        if candidate.is_dir():
            return candidate

    here = Path(__file__).resolve()
    for parent in (here.parents[1], here.parent):
        candidate = parent / "spaih" / "src"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("Could not locate `spaih/src` next to `framework`.")


_SPAIH_SRC = _resolve_spaih_src()
if str(_SPAIH_SRC) not in sys.path:
    sys.path.append(str(_SPAIH_SRC))

from spaih.attention import LastLayerAttentionHook  # noqa: E402


MODEL_PATH = os.environ.get(
    "ATTENTION_HARNESS_MODEL_PATH",
    "OpenGVLab/InternVL3_5-4B",
)
LOGICVISTA_TSV = os.environ.get("ATTENTION_HARNESS_LOGICVISTA_TSV", "")

_THIS_DIR = Path(__file__).resolve().parent
_OUTPUT_ROOT = Path(os.environ.get("ATTENTION_HARNESS_OUTPUT_DIR", str(_THIS_DIR / "outputs")))
OUTPUT_LOG_PATH = Path(
    os.environ.get(
        "ATTENTION_HARNESS_OUTPUT_LOG_PATH",
        str(_OUTPUT_ROOT / "internvl_first_stream_attention_latest.json"),
    )
)
OUTPUT_PLOT_PATH = Path(
    os.environ.get(
        "ATTENTION_HARNESS_OUTPUT_PLOT_PATH",
        str(_OUTPUT_ROOT / "internvl_first_stream_attention_latest.png"),
    )
)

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


class TokenizerAdapter:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer


def load_chat_image(image: Any) -> Any:
    if isinstance(image, str) and os.path.isfile(image):
        with Image.open(image) as img:
            return img.convert("RGB").copy()
    return image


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

    return tmp.name, row["question"].strip(), row["answer"].strip()


def build_intervention_text(step_id: int) -> str:
    return INTERVENTION_TEMPLATE.format(step_id=step_id)


def current_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def build_token_attention_trace(
    processor: TokenizerAdapter,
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


def normalize_eos_token_ids(tokenizer: Any, model: Any) -> set[int]:
    eos_token_ids: set[int] = set()
    for source in (getattr(model, "generation_config", None), getattr(model.language_model, "generation_config", None)):
        generation_eos = getattr(source, "eos_token_id", None) if source is not None else None
        if isinstance(generation_eos, int):
            eos_token_ids.add(generation_eos)
        elif generation_eos:
            eos_token_ids.update(int(token_id) for token_id in generation_eos)

    tokenizer_eos = getattr(tokenizer, "eos_token_id", None)
    if tokenizer_eos is not None:
        eos_token_ids.add(int(tokenizer_eos))
    return eos_token_ids


def render_incremental_text(
    processor: TokenizerAdapter,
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
    if not stripped or not stripped.endswith((".", "。", "!", "！", "?", "？")):
        return False
    sentence_count = count_completed_sentences(stripped)
    if segment_token_count >= FORCE_INTERVENTION_TOKENS and len(stripped) >= MIN_CHARS_BEFORE_INTERVENTION:
        return True
    return (
        segment_token_count >= MIN_TOKENS_BEFORE_INTERVENTION
        and len(stripped) >= MIN_CHARS_BEFORE_INTERVENTION
        and sentence_count >= MIN_SENTENCES_BEFORE_INTERVENTION
    )


def extend_attention_mask(attention_mask: torch.Tensor, token_count: int) -> torch.Tensor:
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


def build_cache_position(past_key_values: Any, token_count: int, device: torch.device) -> torch.Tensor:
    past_length = get_past_length(past_key_values)
    return torch.arange(past_length, past_length + token_count, device=device, dtype=torch.long)


def forward_with_cache(
    language_model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: Any,
    next_sequence_length: int,
) -> Any:
    model_inputs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "use_cache": True,
    }

    position_ids = attention_mask.long().cumsum(dim=-1) - 1
    position_ids = position_ids[:, -input_ids.shape[-1] :].contiguous()
    model_inputs["position_ids"] = position_ids

    try:
        forward_params = inspect.signature(language_model.forward).parameters
        if "cache_position" in forward_params:
            model_inputs["cache_position"] = build_cache_position(
                past_key_values=past_key_values,
                token_count=next_sequence_length,
                device=input_ids.device,
            )
    except Exception:
        pass

    return language_model(**model_inputs, return_dict=True)


def _resolve_local_module_cache(model_path: str) -> None:
    if not os.path.isdir(model_path):
        return
    required = {
        "modeling_internvl_chat.py",
        "configuration_internvl_chat.py",
        "modeling_intern_vit.py",
        "configuration_intern_vit.py",
    }
    if not required.issubset(set(os.listdir(model_path))):
        return

    from transformers.dynamic_module_utils import (
        _compute_local_source_files_hash,
        _sanitize_module_name,
        check_imports,
        create_dynamic_module,
        get_relative_import_files,
    )
    from transformers.utils import HF_MODULES_CACHE, TRANSFORMERS_DYNAMIC_MODULE_NAME

    local_model_name = _sanitize_module_name(os.path.basename(os.path.normpath(model_path)))
    for module_file in ["configuration_internvl_chat.py", "modeling_internvl_chat.py"]:
        resolved_module_file = os.path.join(model_path, module_file)
        modules_needed = check_imports(resolved_module_file)
        local_source_files_hash = _compute_local_source_files_hash(
            model_path, module_file, resolved_module_file, modules_needed
        )
        full_submodule = os.path.sep.join(
            [TRANSFORMERS_DYNAMIC_MODULE_NAME, local_model_name, local_source_files_hash]
        )
        create_dynamic_module(full_submodule)
        submodule_path = Path(HF_MODULES_CACHE) / full_submodule
        files_to_copy = [resolved_module_file] + get_relative_import_files(resolved_module_file)
        for src in files_to_copy:
            dest = submodule_path / Path(src).name
            if not dest.exists():
                dest.write_bytes(Path(src).read_bytes())


def _resolve_dtype(dtype: str) -> torch.dtype:
    value = getattr(torch, dtype, torch.bfloat16)
    return value if isinstance(value, torch.dtype) else torch.bfloat16


def _model_device(model: Any) -> torch.device:
    device = getattr(model, "device", None)
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return torch.device(device)
    return next(model.parameters()).device


def _image_transform(input_size: int):
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def _dynamic_preprocess(
    image: Image.Image,
    min_num: int = 1,
    max_num: int = 6,
    image_size: int = 448,
    use_thumbnail: bool = False,
):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    def find_closest_aspect_ratio(aspect_ratio: float, target_ratios, width: int, height: int, image_size: int):
        best_ratio_diff = float("inf")
        best_ratio = (1, 1)
        area = width * height
        for ratio in target_ratios:
            target_aspect_ratio = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect_ratio)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
        return best_ratio

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def load_image(image_file: str, input_size: int = 448, max_num: int = 6, upscale: bool = False) -> torch.Tensor:
    image = Image.open(image_file).convert("RGB")
    if upscale:
        image = image.resize((image.width * 2, image.height * 2), Image.BILINEAR)
    transform = _image_transform(input_size=input_size)
    images = _dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    return torch.stack([transform(img) for img in images])


def _build_query(model: Any, question: str, num_patches_list: list[int], system_prompt: str = SYSTEM_PROMPT) -> str:
    template = model.conv_template.copy()
    template.system_message = system_prompt
    prompt = PROMPT_TEMPLATE.format(question=question)
    if "<image>" not in prompt:
        prompt = "<image>\n" + prompt
    template.append_message(template.roles[0], prompt)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()
    for num_patches in num_patches_list:
        image_tokens = "<img>" + "<IMG_CONTEXT>" * model.num_image_token * num_patches + "</img>"
        query = query.replace("<image>", image_tokens, 1)
    return query


def _prefill(
    model: Any,
    tokenizer: Any,
    pixel_values: torch.Tensor,
    query: str,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    tokenized = tokenizer(query, return_tensors="pt")
    input_ids = tokenized["input_ids"].to(_model_device(model))
    attention_mask = tokenized["attention_mask"].to(_model_device(model))
    input_embeds = model.language_model.get_input_embeddings()(input_ids)
    B, N, C = input_embeds.shape
    flat_input_ids = input_ids.reshape(B * N)
    flat_embeds = input_embeds.reshape(B * N, C)
    selected = flat_input_ids == model.img_context_token_id
    vit_embeds = model.extract_feature(pixel_values).reshape(-1, C).to(flat_embeds.device)
    if selected.sum() == 0:
        raise ValueError("InternVL prompt does not contain any IMG_CONTEXT tokens.")
    flat_embeds[selected] = vit_embeds[: selected.sum().item()]
    input_embeds = flat_embeds.reshape(B, N, C)
    position_ids = torch.arange(N, device=input_ids.device, dtype=torch.long).unsqueeze(0)
    outputs = model.language_model(
        inputs_embeds=input_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=True,
        return_dict=True,
    )
    return input_ids, attention_mask, outputs


def apply_intervention(
    model: Any,
    tokenizer: TokenizerAdapter,
    full_input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: Any,
    transcript_token_ids: list[int],
    rendered_text: str,
    step_id: int,
) -> tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor, str]:
    intervention_text = build_intervention_text(step_id)
    intervention_ids = tokenizer.tokenizer.encode(intervention_text, add_special_tokens=False)
    if not intervention_ids:
        raise ValueError("Intervention text produced no tokens.")

    intervention_tensor = torch.tensor(
        [intervention_ids],
        device=full_input_ids.device,
        dtype=full_input_ids.dtype,
    )
    full_input_ids = torch.cat([full_input_ids, intervention_tensor], dim=-1)
    attention_mask = extend_attention_mask(attention_mask, intervention_tensor.shape[-1])

    transcript_token_ids.extend(int(token_id) for token_id in intervention_ids)
    rendered_text = render_incremental_text(tokenizer, transcript_token_ids, rendered_text)
    outputs = forward_with_cache(
        model.language_model,
        input_ids=intervention_tensor,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        next_sequence_length=intervention_tensor.shape[-1],
    )
    return full_input_ids, attention_mask, outputs.past_key_values, outputs.logits[:, -1, :], rendered_text


def stream_with_insertions(
    model: Any,
    processor: TokenizerAdapter,
    attention_hook: LastLayerAttentionHook,
    image_path: str,
    question: str,
) -> dict[str, Any]:
    pixel_values = load_image(image_path, max_num=6).to(device=_model_device(model), dtype=torch.bfloat16)
    num_patches_list = [pixel_values.size(0)]
    query = _build_query(model, question, num_patches_list)
    input_ids, attention_mask, outputs = _prefill(model, processor.tokenizer, pixel_values, query)
    attention_hook.reset(input_ids)

    full_input_ids = input_ids
    transcript_token_ids: list[int] = []
    generated_token_ids: list[int] = []
    rendered_text = ""
    model_generated_tokens = 0
    intervention_count = 0
    segment_generated_tokens = 0
    segment_text_start = 0
    max_total_new_tokens = MAX_STEPS * MAX_NEW_TOKENS
    intervention_events: list[dict[str, Any]] = []

    past_key_values = outputs.past_key_values
    next_token_logits = outputs.logits[:, -1, :]
    eos_token_ids = normalize_eos_token_ids(processor.tokenizer, model)

    with torch.inference_mode():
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

            next_token_tensor = next_token[:, None].to(full_input_ids.device)
            full_input_ids = torch.cat([full_input_ids, next_token_tensor], dim=-1)
            attention_mask = extend_attention_mask(attention_mask, 1)
            outputs = forward_with_cache(
                model.language_model,
                input_ids=next_token_tensor,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                next_sequence_length=1,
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
            candidate_step_id = intervention_count + 1
            intervention_text = build_intervention_text(candidate_step_id)
            intervention_events.append(
                {
                    "intervention_index": intervention_count,
                    "step_id": candidate_step_id,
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
                tokenizer=processor,
                full_input_ids=full_input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                transcript_token_ids=transcript_token_ids,
                rendered_text=rendered_text,
                step_id=candidate_step_id,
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
        "input_token_count": int(input_ids.shape[-1]),
        "generated_token_count": len(generated_token_ids),
        "transcript_token_count": len(transcript_token_ids),
        "intervention_count": intervention_count,
        "intervention_events": intervention_events,
        "monitor_skip_count": 0,
        "monitor_skip_events": [],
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


def save_run_log(payload: dict[str, Any], output_path: str | Path = OUTPUT_LOG_PATH) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return destination


def plot_attention_trace(result: dict[str, Any], output_path: str | Path = OUTPUT_PLOT_PATH) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    token_trace = result.get("token_attention_trace", [])
    x_values, y_values = [], []
    for item in token_trace:
        ratio = item.get("visual_attention_ratio")
        if ratio is None:
            continue
        x_values.append(int(item["token_index"]))
        y_values.append(float(ratio))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(x_values, y_values, color="#1f77b4", linewidth=1.5, label="Visual Attention Ratio")
    ax.set_title("Per-Token Visual Attention Ratio")
    ax.set_xlabel("Generated Token Index")
    ax.set_ylabel("Visual Attention Ratio")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return destination


def main() -> None:
    model_path = MODEL_PATH
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
    _resolve_local_module_cache(model_path)
    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto",
    ).eval()
    attention_hook = LastLayerAttentionHook(
        model,
        image_token_id=tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>"),
        capture_impl="eager",
    )
    attention_hook.register()
    try:
        image_path, question, answer = load_logicvista_first_sample()
        result = stream_with_insertions(
            model=model,
            processor=TokenizerAdapter(tokenizer),
            attention_hook=attention_hook,
            image_path=image_path,
            question=question,
        )
        print("\n===== FINAL TRANSCRIPT =====")
        print((result.get("final_text") or "").strip())
        save_run_log(result)
        plot_attention_trace(result)
        print(f"gold={answer}")
    finally:
        attention_hook.remove()


if __name__ == "__main__":
    main()
