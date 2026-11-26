"""
LLM coaching layer.

Takes the structured recommendation object from recommendations.py and
rephrases it into a natural-language coaching message. This module NEVER
decides what to recommend -- it only phrases what recommendations.py already
decided. The system prompt explicitly forbids introducing any factor,
number, or cause not present in the structured object it's given.

If ANTHROPIC_API_KEY is not set, falls back to a deterministic template that
still only uses real computed values from the structured object -- it never
silently mocks or fabricates an LLM response.
"""
from __future__ import annotations

import json
import os

MODEL = "claude-sonnet-5"

SYSTEM_PROMPT = """You are a driving coach voice for the DriveWise AI app. You will be given a \
JSON object describing a driver's tiered recommendation plan, already computed by a deterministic \
rules engine (weighted score, SHAP-ranked factors, counterfactual targets, and event-log context).

Rules you must follow exactly:
1. You ONLY rephrase what is in the provided JSON into warm, encouraging, natural language. You are \
the explainer, never the decider.
2. Never state a factor, number, cause, or event-log detail that is not present in the JSON you were \
given. Do not invent statistics, do not round differently than provided, do not infer causes not \
stated in the "context" fields.
3. If a field is null (e.g. no target value), do not invent one -- omit it or phrase around it.
4. Keep the tone specific and grounded: reference the actual factor labels and numbers given.
5. Length: 2-4 short sentences. No bullet lists, no headers -- this is spoken-style coaching copy.
"""


def _template_fallback(recommendation: dict) -> str:
    """Deterministic, still-grounded message used when no API key is configured."""
    tier = recommendation["tier"]
    items = recommendation["items"]
    notes = recommendation.get("notes", [])

    if tier == "reinforcement":
        item = items[0]
        return (
            f"Great driving overall -- your {item['factor_label']} is your strongest factor "
            f"(current value {item['current']}). Keep up what you're doing here."
        )

    if tier == "targeted_tips":
        parts = []
        for item in items:
            target_str = f", aim for around {item['target']}" if item.get("target") is not None else ""
            parts.append(f"work on {item['factor_label']} (currently {item['current']}{target_str})")
        return "A couple of targeted areas to improve: " + "; and ".join(parts) + "."

    # structured_plan
    parts = []
    for item in items:
        target_str = f" toward a target of {item['target']}" if item.get("target") is not None else ""
        ctx = f" {item['context']}" if item.get("context") else ""
        parts.append(f"{item['priority']}) {item['factor_label']}: currently {item['current']}{target_str}.{ctx}")
    message = "Your risk profile needs attention. Top priorities: " + " ".join(parts)
    if notes:
        message += " " + " ".join(notes)
    return message


def _call_claude(recommendation: dict) -> str | None:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None

    try:
        import anthropic
    except ImportError:
        return None

    client = anthropic.Anthropic(api_key=api_key)
    user_payload = json.dumps(recommendation, indent=2)

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=400,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"Here is the structured recommendation plan (JSON):\n\n{user_payload}\n\n"
                    "Phrase this as a short coaching message following the system rules.",
                }
            ],
        )
    except Exception:  # noqa: BLE001 -- any API failure falls back to the template, never crashes the request
        return None

    text_blocks = [b.text for b in response.content if getattr(b, "type", None) == "text"]
    if not text_blocks:
        return None
    return "".join(text_blocks).strip()


def generate_coaching_message(recommendation: dict) -> tuple[str, str]:
    """
    Returns (message, source) where source is "llm" or "template".
    """
    llm_message = _call_claude(recommendation)
    if llm_message:
        return llm_message, "llm"
    return _template_fallback(recommendation), "template"


if __name__ == "__main__":
    sample = {
        "tier": "structured_plan",
        "weighted_score": 42.1,
        "items": [
            {
                "factor": "harsh_brake_events_per_100km",
                "factor_label": "harsh braking",
                "current": 9.9,
                "target": 5.6,
                "context": "38% of harsh braking events cluster right after turns, not on straightaways -- entry speed into turns is often too high.",
                "priority": 1,
            },
            {
                "factor": "speeding_pct_of_trip",
                "factor_label": "speeding",
                "current": 17.0,
                "target": 2.8,
                "context": "6 over-speed-limit events recorded across recent trips.",
                "priority": 2,
            },
        ],
        "notes": [],
    }
    message, source = generate_coaching_message(sample)
    print(f"[{source}] {message}")
