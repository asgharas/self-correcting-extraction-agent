import json as jsonlib
import logging
from client.client import client, MODEL

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_SEMANTIC = (
    "You judge whether two short phrases describe the same thing in the context "
    "of customer service call notes. Match on the core subject or issue, not "
    "surface phrasing. Two phrases that refer to the same underlying problem or "
    "service should match even if they differ only in:\n"
    "- leading action verbs: schedule, scheduling, set up, book, arrange, "
    "request, requesting, follow up on, following up on, get, call about\n"
    "- articles: a, an, the\n"
    "- possessives: my, your, our, their\n"
    "- minor word-order or tense variation that does not change meaning\n"
    "\n"
    "Do NOT match phrases that differ in substantive meaning. Specifically:\n"
    "- a quote or estimate request is NOT the same as the service itself "
    "(e.g. 'duct cleaning quote' is different from 'duct cleaning')\n"
    "- an inspection or diagnostic is NOT the same as a repair or replacement\n"
    "- different subjects or systems do not match (e.g. furnace vs water heater)\n"
    "- losing a critical qualifier that changes urgency or scope is NOT a match "
    "(e.g. 'no heat with an infant in the house' is different from 'no heat')\n"
    "\n"
    "Respond with ONLY this JSON, no prose: "
    '{"same": true} or {"same": false}.'
)


def _normalize(v) -> str:
    return str(v).strip().lower()


def semantic_match(actual, expected) -> bool:
    if actual is None or expected is None:
        return actual == expected

    if _normalize(actual) == _normalize(expected):
        return True

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_SEMANTIC},
                {"role": "user", "content": f"A: {actual}\nB: {expected}\nDo A and B describe the same thing?"},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        verdict = jsonlib.loads(resp.choices[0].message.content)
        return bool(verdict.get("same", False))
    except Exception:
        logger.exception("semantic_match LLM call failed; falling back to exact equality")
        return False
