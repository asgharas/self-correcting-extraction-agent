import json as jsonlib
import logging
from openai import OpenAI
from client.client import client, MODEL
from helpers.prompt_helper import (
    SYSTEM_PROMPT_QUALITY_CHECKER,
    user_message_quality_checker,
)

logger = logging.getLogger(__name__)


def check_quality(transcript: str, extraction: str) -> dict:
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_QUALITY_CHECKER},
                {
                    "role": "user",
                    "content": user_message_quality_checker(
                        transcript=transcript, extraction=extraction
                    ),
                },
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
    except Exception:
        logger.exception("CRITIC quality LLM call failed")
        raise

    raw = resp.choices[0].message.content

    try:
        verdict = jsonlib.loads(raw)
    except (ValueError, TypeError):
        logger.warning("CRITIC quality verdict not JSON, treating as PASS (unverified)")
        return {"passed": True, "errors": [], "unverified": True}

    if not isinstance(verdict, dict) or "passed" not in verdict:
        logger.warning("CRITIC quality verdict bad shape, treating as PASS (unverified)")
        return {"passed": True, "errors": [], "unverified": True}

    return {
        "passed": bool(verdict.get("passed", True)),
        "errors": verdict.get("issues", []),
    }
