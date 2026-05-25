import logging
from openai import OpenAI
from helpers.prompt_helper import *
from helpers.type_label_helper import schema_to_prompt
from client.client import client, MODEL

logger = logging.getLogger(__name__)


def extract(transcript: str, schema: dict, feedback: dict | None = None) -> str:
    schema_text = schema_to_prompt(schema)

    if feedback is None:
        user_msg = user_message_first_turn(schema_text, transcript)
    else:
        user_msg = user_message_correction_turn(
            schema_text=schema_text,
            transcript=transcript,
            previous_extraction=feedback["previous"],
            error_list=feedback["errors"],
        )

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_WORKER},
                {"role": "user", "content": user_msg},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
    except Exception:
        logger.exception("WORKER LLM call failed")
        raise

    return resp.choices[0].message.content
