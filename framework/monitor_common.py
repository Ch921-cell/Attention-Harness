"""Shared paper-aligned Monitor components for Attention Harness.

Implements:
- Bounded Skill Library (Main Sec. 3.4 & Supp. Sec. B.1)
- Monitor Decision Prompt & interleaved multimodal input builder (Supp. Sec. B.1)
- Intervention History formatting and non-duplicate filtering (Main Sec. 3.5)
- Step-level Intrinsic Dashboard rendering wrapper (Main Sec. 3.2)
"""
from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from spaih.dashboard import render_attention_trend_plot, render_spatial_heatmap_overlay


MONITOR_MAX_NEW_TOKENS = 1024
ATTENTION_SUMMARY_WINDOW = 8
MONITOR_MIN_TOKENS_BEFORE_REVIEW = 36
MONITOR_MIN_CHARS_BEFORE_REVIEW = 120
MONITOR_MIN_SENTENCES_BEFORE_REVIEW = 2
FORCE_MONITOR_REVIEW_TOKENS = 96
MAX_MONITOR_INTERVENTIONS = int(os.environ.get("ATTENTION_HARNESS_MAX_INTERVENTIONS", "10"))
INTERVENTION_COOLDOWN_TOKENS = 96
INTERVENTION_REPEAT_SIMILARITY = 0.72
CONSECUTIVE_SAME_SKILL_SIMILARITY = {"Claim-Check": 0.62, "default": 0.70}

MONITOR_SKILL_LIBRARY = [
    {
        "name": "Evidence-Recall",
        "format": "[Evidence-Recall: <subject>]",
        "failure_mode": "Low Visual Engagement",
        "use_case": "the step lacks general visual support",
        "rendered_intervention": "Focus on task subject: <subject>.",
    },
    {
        "name": "Attribute-Inspect",
        "format": "[Attribute-Inspect: <subject> | <attribute-or-relation>]",
        "failure_mode": "Low Visual Engagement",
        "use_case": "the target is known but one of its attributes, values, or relations is uncertain",
        "rendered_intervention": "Inspect <subject>: <attribute-or-relation>.",
    },
    {
        "name": "Target-Locate",
        "format": "[Target-Locate: <target>]",
        "failure_mode": "Task Visual Mismatch",
        "use_case": "the location of an entity or region is uncertain",
        "rendered_intervention": "Locate in the image: <target>.",
    },
    {
        "name": "Claim-Check",
        "format": "[Claim-Check: <claim>]",
        "failure_mode": "Task Visual Mismatch",
        "use_case": "an explicit composite visual claim cannot be reduced to location or attribute inspection",
        "rendered_intervention": "Verify: <claim>.",
    },
]

SKILL_ARGUMENT_LIMITS = {
    "Evidence-Recall": 6,
    "Target-Locate": 6,
    "Claim-Check": 12,
    "Attribute-Inspect": 12,
}
ATTRIBUTE_INSPECT_SUBJECT_LIMIT = 6

MONITOR_SYSTEM_PROMPT = (
    "You are a bounded monitor for a visual reasoning trace. Diagnose only the most "
    "recently completed actor step. Do not answer the question, continue the solution, "
    "calculate a result, or rewrite any actor step. Return exactly one allowed action or "
    "NO_INTERVENTION."
)

MONITOR_PROMPT_TEMPLATE = """Decision instruction: Review actor step {review_index}. First identify the image evidence needed to support that step. Use the visual-use trend plot to inspect changes in visual attention, and compare the heatmap with the original image to inspect spatial focus. Treat these attention signals as diagnostic cues, not proof that the step is correct.

Original question image: <image>
Question:
{question}

Completed actor steps:
{current_reasoning}

Visual-use trend plot: <trend_plot>
Spatial attention heatmap: <heatmap>

Intervention history:
{previous_interventions}

Apply the following decision order:
- Use Target-Locate when the location of an entity or region is uncertain.
- Otherwise, use Attribute-Inspect when the target is known but one of its attributes, values, or relations is uncertain.
- Otherwise, use Claim-Check for an explicit composite visual claim that cannot be reduced to location or attribute inspection.
- Otherwise, use Evidence-Recall when the step lacks general visual support.
- Output NO_INTERVENTION when the step is adequately supported by the image or when the inputs provide no basis for a visual check.

Follow these output constraints:
- Output exactly one item from the required format. Do not include an explanation, answer, calculation, or replacement reasoning.
- Copy every slot as a contiguous span from the question or completed actor steps.
- Keep subject and target slots to at most 6 words. Keep claim and full subject–attribute/relation slots to at most 12 words.
- For Attribute-Inspect, copy both a subject and an attribute or relation, separated by exactly one | character.
- Do not repeat an exact skill–slot pair or textual cue in the intervention history. The same target may be used with a different skill or attribute when required by the current step.

If no valid, non-duplicate action can be expressed within this grammar, output exactly NO_INTERVENTION.

Output only one of the following:
- NO_INTERVENTION
- [Evidence-Recall: <subject>]
- [Claim-Check: <claim>]
- [Target-Locate: <target>]
- [Attribute-Inspect: <subject> | <attribute-or-relation>]"""

MONITOR_INSERTION_TEMPLATE = "\n[Monitor Intervention {step_id}: {intervention_text}]\nStep {step_id}: "

_STEP_MARKER_PREFIX_RE = re.compile(r"^\s*Step\s+\d+\s*:\s*", flags=re.IGNORECASE)
_STEP_HEADER_RE = re.compile(r"(?:^|\n)\s*Step\s+(\d+)\s*:", flags=re.IGNORECASE)


def current_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def compute_next_step_id(rendered_text: str, intervention_count: int) -> int:
    """Return a strictly advancing step index so interventions never rewind step numbers."""
    seen_steps = [int(match.group(1)) for match in _STEP_HEADER_RE.finditer(rendered_text)]
    max_seen_step = max(seen_steps) if seen_steps else 0
    return max(intervention_count + 2, max_seen_step + 1)


def format_previous_interventions(previous_interventions: list[str]) -> str:
    if not previous_interventions:
        return "(none)"
    return "\n".join(
        f"{index}. {intervention}"
        for index, intervention in enumerate(previous_interventions, start=1)
    )


def build_monitor_prompt(
    question: str,
    current_reasoning: str,
    review_index: int,
    previous_interventions: list[str],
) -> str:
    return MONITOR_PROMPT_TEMPLATE.format(
        question=question,
        current_reasoning=current_reasoning.strip() or "(no reasoning yet)",
        review_index=review_index,
        previous_interventions=format_previous_interventions(previous_interventions),
    )


def build_monitor_insertion_text(
    step_id: int,
    intervention_text: str,
    skill_name: str | None = None,
    intervention_mode: str | None = None,
) -> str:
    mode = (
        intervention_mode
        or os.environ.get("ATTENTION_HARNESS_INTERVENTION_MODE", "full")
    ).strip().lower()
    if mode == "skill_name_only":
        resolved = (skill_name or "").strip()
        if not resolved:
            raise ValueError("Monitor intervention requires a skill name in skill_name_only mode.")
    elif mode == "full":
        resolved = intervention_text.strip()
    else:
        raise ValueError(
            f"Unsupported ATTENTION_HARNESS_INTERVENTION_MODE={mode!r}; expected 'full' or 'skill_name_only'."
        )
    return MONITOR_INSERTION_TEMPLATE.format(
        step_id=step_id,
        intervention_text=resolved,
    )


def truncate_skill_argument(text: str, max_words: int) -> str:
    words = text.strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def render_skill_intervention(skill_name: str, argument: str | None) -> str:
    if skill_name == "Evidence-Recall":
        subject = truncate_skill_argument(argument or "task subject", SKILL_ARGUMENT_LIMITS["Evidence-Recall"])
        return f"Focus on task subject: {subject}."
    if skill_name == "Attribute-Inspect":
        raw_arg = (argument or "").strip()
        if "|" in raw_arg:
            subj_raw, attr_raw = raw_arg.split("|", 1)
        else:
            subj_raw, attr_raw = raw_arg, "visual attribute"
        subject = truncate_skill_argument(subj_raw or "target", ATTRIBUTE_INSPECT_SUBJECT_LIMIT)
        remaining = max(SKILL_ARGUMENT_LIMITS["Attribute-Inspect"] - len(subject.split()), 1)
        attribute = truncate_skill_argument(attr_raw or "visual attribute", remaining)
        return f"Inspect {subject}: {attribute}."
    if skill_name == "Target-Locate":
        target = truncate_skill_argument(argument or "target entity", SKILL_ARGUMENT_LIMITS["Target-Locate"])
        return f"Locate in the image: {target}."
    if skill_name == "Claim-Check":
        claim = truncate_skill_argument(argument or "current claim", SKILL_ARGUMENT_LIMITS["Claim-Check"])
        return f"Verify: {claim}."
    raise ValueError(f"Unsupported monitor skill: {skill_name}")


def parse_monitor_skill_selection(raw_text: str) -> dict[str, Any]:
    cleaned = " ".join(raw_text.replace("\r", " ").split()).strip()
    if not cleaned:
        return {
            "selection_text": "",
            "intervention_text": "NO_INTERVENTION",
            "skill_name": None,
            "skill_argument": None,
            "parse_status": "empty_output",
        }
    if cleaned.upper().startswith("NO_INTERVENTION"):
        return {
            "selection_text": "NO_INTERVENTION",
            "intervention_text": "NO_INTERVENTION",
            "skill_name": None,
            "skill_argument": None,
            "parse_status": "no_intervention",
        }

    skill_pattern = re.compile(
        r"\[(Evidence-Recall|Claim-Check|Target-Locate|Attribute-Inspect):\s*([^\]]+)\]"
    )
    match = skill_pattern.search(cleaned)
    if match is None:
        return {
            "selection_text": cleaned,
            "intervention_text": "NO_INTERVENTION",
            "skill_name": None,
            "skill_argument": None,
            "parse_status": "invalid_skill_format",
        }

    skill_name = match.group(1)
    raw_arg = match.group(2).strip()
    if not raw_arg:
        return {
            "selection_text": cleaned,
            "intervention_text": "NO_INTERVENTION",
            "skill_name": None,
            "skill_argument": None,
            "parse_status": "invalid_skill_format",
        }

    if skill_name == "Attribute-Inspect":
        if raw_arg.count("|") != 1:
            return {
                "selection_text": cleaned,
                "intervention_text": "NO_INTERVENTION",
                "skill_name": None,
                "skill_argument": None,
                "parse_status": "invalid_skill_format",
            }
        subj_part, attr_part = [part.strip() for part in raw_arg.split("|", 1)]
        if not subj_part or not attr_part:
            return {
                "selection_text": cleaned,
                "intervention_text": "NO_INTERVENTION",
                "skill_name": None,
                "skill_argument": None,
                "parse_status": "invalid_skill_format",
            }
        subject = truncate_skill_argument(subj_part, ATTRIBUTE_INSPECT_SUBJECT_LIMIT)
        remaining = SKILL_ARGUMENT_LIMITS["Attribute-Inspect"] - len(subject.split())
        if remaining <= 0:
            return {
                "selection_text": cleaned,
                "intervention_text": "NO_INTERVENTION",
                "skill_name": None,
                "skill_argument": None,
                "parse_status": "invalid_skill_format",
            }
        attribute = truncate_skill_argument(attr_part, remaining)
        skill_argument = f"{subject} | {attribute}"
    else:
        skill_argument = truncate_skill_argument(raw_arg, SKILL_ARGUMENT_LIMITS[skill_name])
        if not skill_argument:
            return {
                "selection_text": cleaned,
                "intervention_text": "NO_INTERVENTION",
                "skill_name": None,
                "skill_argument": None,
                "parse_status": "invalid_skill_format",
            }

    selection_text = f"[{skill_name}: {skill_argument}]"
    intervention_text = render_skill_intervention(skill_name, skill_argument)
    return {
        "selection_text": selection_text,
        "intervention_text": intervention_text,
        "skill_name": skill_name,
        "skill_argument": skill_argument,
        "parse_status": "ok",
    }


def summarize_attention_context(attention_samples: list[dict[str, Any]]) -> dict[str, Any]:
    decode_samples = [sample for sample in attention_samples if sample.get("capture_kind") == "decode"]
    ratios = [
        float(sample["visual_attention_ratio"])
        for sample in decode_samples
        if sample.get("visual_attention_ratio") is not None
    ]

    if not ratios:
        return {
            "decode_token_count": 0,
            "latest_ratio": None,
            "recent_window_mean": None,
            "recent_window_min": None,
            "recent_window_max": None,
            "overall_mean": None,
            "overall_min": None,
            "overall_max": None,
            "trend_hint": "no_decode_samples",
            "recent_ratios": [],
        }

    latest_ratio = ratios[-1]
    recent_ratios = ratios[-ATTENTION_SUMMARY_WINDOW:]
    recent_mean = sum(recent_ratios) / len(recent_ratios)
    recent_min = min(recent_ratios)
    recent_max = max(recent_ratios)
    overall_mean = sum(ratios) / len(ratios)
    overall_min = min(ratios)
    overall_max = max(ratios)
    if len(recent_ratios) >= 2 and recent_ratios[-1] < recent_ratios[0]:
        trend_hint = "recently_decreasing"
    elif len(recent_ratios) >= 2 and recent_ratios[-1] > recent_ratios[0]:
        trend_hint = "recently_increasing"
    else:
        trend_hint = "recently_flat"
    return {
        "decode_token_count": len(ratios),
        "latest_ratio": round(latest_ratio, 6),
        "recent_window_mean": round(recent_mean, 6),
        "recent_window_min": round(recent_min, 6),
        "recent_window_max": round(recent_max, 6),
        "overall_mean": round(overall_mean, 6),
        "overall_min": round(overall_min, 6),
        "overall_max": round(overall_max, 6),
        "trend_hint": trend_hint,
        "recent_ratios": [round(value, 6) for value in recent_ratios],
    }


def save_monitor_attention_review_plot(
    ratios: list[float],
    decision_index: int,
    output_dir: str | Path,
) -> Path | None:
    return render_attention_trend_plot(
        ratios=ratios,
        decision_index=decision_index,
        output_dir=output_dir,
    )


def save_monitor_attention_heatmap(
    image_path: str | Path,
    spatial_grid: Any,
    decision_index: int,
    output_dir: str | Path,
) -> Path | None:
    return render_spatial_heatmap_overlay(
        image_path=image_path,
        spatial_grid=spatial_grid,
        decision_index=decision_index,
        output_dir=output_dir,
    )


def is_segment_content_token(current_segment_text: str) -> bool:
    """Return True once the segment advances past any leading ``Step N:`` marker."""
    if not current_segment_text.strip():
        return False
    without_marker = _STEP_MARKER_PREFIX_RE.sub("", current_segment_text, count=1)
    return bool(without_marker.strip())


def is_sentence_boundary(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and stripped.endswith((".", "。", "!", "！", "?", "？"))


def count_sentences(text: str) -> int:
    return sum(text.count(mark) for mark in (".", "。", "!", "！", "?", "？"))


def normalize_text_for_overlap(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def jaccard_similarity(text_a: str, text_b: str) -> float:
    tokens_a = set(normalize_text_for_overlap(text_a))
    tokens_b = set(normalize_text_for_overlap(text_b))
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / max(len(tokens_a | tokens_b), 1)


def detect_repeated_intervention(
    skill_name: str | None,
    skill_argument: str | None,
    intervention_text: str,
    selection_text: str,
    previous_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Enforce non-duplication while allowing the same target with a different skill."""
    if skill_name is None:
        return {"is_repeat": False, "reason": "no_skill"}

    normalized_argument = (skill_argument or "").strip().lower()
    normalized_intervention = intervention_text.strip().lower()
    normalized_selection = selection_text.strip().lower()

    if previous_events:
        last = previous_events[-1]
        prev_skill = last.get("monitor_skill_name")
        prev_int = (last.get("monitor_intervention_text") or "").strip().lower()
        if prev_skill == skill_name and prev_int and normalized_intervention:
            sim = jaccard_similarity(normalized_intervention, prev_int)
            thr = CONSECUTIVE_SAME_SKILL_SIMILARITY.get(
                skill_name, CONSECUTIVE_SAME_SKILL_SIMILARITY["default"]
            )
            if sim >= thr:
                return {
                    "is_repeat": True,
                    "reason": "consecutive_same_skill_similar",
                    "matched_event_step_id": last.get("step_id"),
                    "intervention_similarity": round(sim, 6),
                    "threshold": thr,
                }

    for event in reversed(previous_events):
        previous_intervention = (event.get("monitor_intervention_text") or "").strip().lower()
        previous_selection = (event.get("monitor_selection_text") or "").strip().lower()
        if normalized_selection and normalized_selection == previous_selection:
            return {
                "is_repeat": True,
                "reason": "same_selection_text",
                "matched_event_step_id": event.get("step_id"),
            }
        if normalized_intervention and normalized_intervention == previous_intervention:
            return {
                "is_repeat": True,
                "reason": "same_intervention_text",
                "matched_event_step_id": event.get("step_id"),
            }

        previous_skill = event.get("monitor_skill_name")
        previous_argument = (event.get("monitor_skill_argument") or "").strip().lower()
        if previous_skill != skill_name:
            continue
        if not normalized_argument and not previous_argument:
            return {
                "is_repeat": True,
                "reason": "same_skill_no_argument",
                "matched_event_step_id": event.get("step_id"),
            }
        similarity = jaccard_similarity(normalized_argument, previous_argument)
        if similarity >= INTERVENTION_REPEAT_SIMILARITY:
            return {
                "is_repeat": True,
                "reason": "same_skill_similar_argument",
                "matched_event_step_id": event.get("step_id"),
                "argument_similarity": round(similarity, 6),
            }
    return {"is_repeat": False, "reason": "not_repeated"}


def detect_reasoning_stall(segment_text: str) -> dict[str, Any]:
    stripped = segment_text.strip()
    if not stripped:
        return {
            "stalled": False,
            "reason": "empty_segment",
        }

    repeated_markers = [
        "both ",
        "however",
        "upon closer inspection",
        "recheck",
        "again",
        "still",
        "need to check",
    ]
    repeated_marker_hits = sum(stripped.lower().count(marker) for marker in repeated_markers)

    sentences = [part.strip() for part in re.split(r"[。.!?！？]+", stripped) if part.strip()]
    last_sentence = sentences[-1] if sentences else stripped
    previous_sentence = sentences[-2] if len(sentences) >= 2 else ""
    overlap = 0.0
    if last_sentence and previous_sentence:
        last_tokens = set(normalize_text_for_overlap(last_sentence))
        previous_tokens = set(normalize_text_for_overlap(previous_sentence))
        if last_tokens or previous_tokens:
            overlap = len(last_tokens & previous_tokens) / max(len(last_tokens | previous_tokens), 1)

    stalled = repeated_marker_hits >= 2 or overlap >= 0.6
    if repeated_marker_hits >= 2:
        reason = "repeated_markers"
    elif overlap >= 0.6:
        reason = "high_sentence_overlap"
    else:
        reason = "no_stall_detected"
    return {
        "stalled": stalled,
        "reason": reason,
        "repeated_marker_hits": repeated_marker_hits,
        "sentence_overlap": round(overlap, 6),
    }


def should_request_monitor_review(
    segment_text: str,
    segment_token_count: int,
    tokens_since_last_intervention: int,
) -> tuple[bool, dict[str, Any]]:
    stripped = segment_text.strip()
    if not stripped:
        return False, {"reason": "empty_segment"}
    if not is_sentence_boundary(stripped):
        return False, {"reason": "not_sentence_boundary"}
    if tokens_since_last_intervention < INTERVENTION_COOLDOWN_TOKENS:
        return False, {
            "reason": "cooldown_after_intervention",
            "tokens_since_last_intervention": tokens_since_last_intervention,
        }

    sentence_count = count_sentences(stripped)
    stall_context = detect_reasoning_stall(stripped)
    strong_length = (
        segment_token_count >= MONITOR_MIN_TOKENS_BEFORE_REVIEW
        and len(stripped) >= MONITOR_MIN_CHARS_BEFORE_REVIEW
        and sentence_count >= MONITOR_MIN_SENTENCES_BEFORE_REVIEW
    )
    forced_length = segment_token_count >= FORCE_MONITOR_REVIEW_TOKENS

    if strong_length and stall_context["stalled"]:
        return True, {
            "reason": "stall_detected",
            "stall_context": stall_context,
            "sentence_count": sentence_count,
            "tokens_since_last_intervention": tokens_since_last_intervention,
        }
    if strong_length and sentence_count >= 3:
        return True, {
            "reason": "multi_sentence_review",
            "stall_context": stall_context,
            "sentence_count": sentence_count,
            "tokens_since_last_intervention": tokens_since_last_intervention,
        }
    if forced_length:
        return True, {
            "reason": "forced_length_review",
            "stall_context": stall_context,
            "sentence_count": sentence_count,
            "tokens_since_last_intervention": tokens_since_last_intervention,
        }
    return False, {
        "reason": "length_or_boundary_not_met",
        "stall_context": stall_context,
        "sentence_count": sentence_count,
        "tokens_since_last_intervention": tokens_since_last_intervention,
    }


def interleave_qwen_prompt_images(
    prompt: str,
    image_slots: dict[str, Any],
) -> list[dict[str, Any]]:
    """Replace ``<image>``, ``<trend_plot>``, ``<heatmap>`` markers with multimodal parts."""
    marker_pattern = re.compile(r"(<image>|<trend_plot>|<heatmap>)")
    parts: list[dict[str, Any]] = []
    cursor = 0
    for match in marker_pattern.finditer(prompt):
        prefix = prompt[cursor : match.start()]
        if prefix:
            parts.append({"type": "text", "text": prefix})
        token = match.group(1)
        image_value = image_slots.get(token)
        if image_value is not None:
            parts.append({"type": "image", "image": image_value})
        else:
            parts.append({"type": "text", "text": "(unavailable)"})
        cursor = match.end()
    tail = prompt[cursor:]
    if tail:
        parts.append({"type": "text", "text": tail})
    return parts
