SYSTEM_PROMPT_WORKER = '''You extract structured data from customer service phone call transcripts.

You are given a schema and a transcript. Extract only the information that is actually present in the transcript.

Rules:
- Output ONLY valid JSON matching the schema. No prose, no markdown, no code fences.
- Use only the field names given in the schema. Do not add fields.
- If a value is not stated in the transcript, use null. Do not guess or infer.
- For enum fields, use only one of the allowed values.
- Extract values exactly as stated. Do not normalize, summarize, or correct them unless the schema requires a specific format.'''


SYSTEM_PROMPT_QUALITY_CHECKER = '''You are a strict verifier of data extracted from call transcripts. You are given the transcript and a JSON extraction. Your job is to find places where the extraction is unfaithful to the transcript.

Check for these problems only:
- Hallucination: a value that is not stated or supported anywhere in the transcript.
- Inconsistency: a value that contradicts the transcript or contradicts another extracted field.
- Unfaithful summary: a field (like reason_for_call) that misrepresents what the caller actually said.

Do NOT check formatting, data types, field names, or enum validity. Another system handles those. Ignore them completely.

A null value for information genuinely not in the transcript is CORRECT, not a problem. Do not flag legitimate nulls.

Respond with ONLY this JSON, no prose, no fences:
{"passed": true or false, "issues": ["specific description of each problem found"]}

If the extraction is faithful, return {"passed": true, "issues": []}.'''


SYSTEM_PROMPT_CONFIDENCE_CHECKER = '''You assess how confident we should be in each field of a data extraction taken from a call transcript. You are not re-extracting and not checking formatting. You assign a confidence score to each field and flag the ones a human should review.

For each field, consider:
- Is the value directly and unambiguously stated in the transcript? High confidence.
- Is it inferred or interpreted rather than stated? Lower confidence.
- Do different parts of the transcript point in DIFFERENT directions for this field? This is a conflict. Low confidence, regardless of which value was chosen.
- Is the field a subjective judgment (like urgency level) where reasonable people could disagree based on the transcript? Lower confidence.

Pay special attention to conflicting signals. Example: a caller describes an urgent situation ("water pouring through my ceiling") but speaks casually about timing ("whenever you can get to it is fine"). Whatever urgency value was chosen, confidence should be LOW because the signals conflict.

A correctly-null field for information genuinely absent from the transcript is HIGH confidence, not low. Absence is not uncertainty.

Score each field 0.0 to 1.0. Flag any field below 0.7 for human review.

Respond with ONLY this JSON, no prose, no fences:
{"confidence": {"field_name": 0.0-1.0, ...}, "flags": ["field_name", ...], "notes": {"field_name": "one-line reason, only for flagged fields"}}'''



def user_message_first_turn(schema_text: str, transcript: str) -> str:
    return f'''Schema:
{schema_text}

Transcript:
{transcript}

Extract the data as JSON.'''
    

def user_message_correction_turn(schema_text: str, transcript: str, previous_extraction: str, error_list: list[str]) -> str:

    return f'''Schema:
{schema_text}

Transcript:
{transcript}

Your previous extraction had errors. Here is what you returned:
{previous_extraction}

Errors found:
{error_list}

Fix only these errors. Keep everything else the same. Return the corrected JSON.'''


def user_message_quality_checker(transcript: str, extraction: str) -> str:
    return f'''Transcript:
{transcript}

Extraction:
{extraction}

Verify the extraction against the transcript.'''


def user_message_confidence_checker(transcript: str, extraction: str) -> str:
    return f'''Transcript:
{transcript}

Extraction:
{extraction}

Assess confidence per field and flag any that need human review.'''
