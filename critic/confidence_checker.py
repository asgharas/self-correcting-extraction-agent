import json as jsonlib
import logging
from client.client import client, MODEL
from helpers.prompt_helper import (
    SYSTEM_PROMPT_CONFIDENCE_CHECKER,
    user_message_confidence_checker,
)

logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.7


def check_confidence(transcript: str, extraction: str) -> dict:
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_CONFIDENCE_CHECKER},
                {
                    "role": "user",
                    "content": user_message_confidence_checker(transcript, extraction),
                },
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
    except Exception:
        logger.exception("CONFIDENCE LLM call failed")
        raise

    raw = resp.choices[0].message.content

    try:
        verdict = jsonlib.loads(raw)
    except (ValueError, TypeError):
        logger.warning("CONFIDENCE verdict not JSON, marking unscored")
        return {"confidence": {}, "flags": [], "unscored": True}

    if not isinstance(verdict, dict) or "confidence" not in verdict:
        logger.warning("CONFIDENCE verdict bad shape, marking unscored")
        return {"confidence": {}, "flags": [], "unscored": True}

    confidence = verdict.get("confidence", {})
    # Enforce the threshold here rather than trusting the LLM to apply
    # its own cutoff consistently.
    flags = [
        f
        for f, score in confidence.items()
        if isinstance(score, (int, float)) and score < CONFIDENCE_THRESHOLD
    ]

    return {
        "confidence": confidence,
        "flags": flags,
        "notes": verdict.get("notes", {}),
    }
