import json as jsonlib


def check_format(raw: str, schema: dict) -> dict:
    errors = []

    try:
        data = jsonlib.loads(raw)
    except (ValueError, TypeError) as e:
        return {"passed": False, "errors": [f"output is not valid JSON: {e}"]}

    if not isinstance(data, dict):
        return {"passed": False, "errors": ["output is not a JSON object"]}

    required = [k for k, r in schema.items() if r.get("required", False)]
    for field in required:
        if field not in data:
            errors.append(f"missing required field: {field}")
        elif data.get(field, None) in ("", None):
            errors.append(f"required field is empty: {field}")
        elif not isinstance(data[field], schema[field]["type"]):
            errors.append(f"'{field}' is empty or not the required type: '{schema[field]['type']}'")

    extra_fields = [x for x in data.keys() if x not in schema]
    if len(extra_fields) > 0:
        errors.append(f"extra fields found in output: {extra_fields}")

    enum_fields = [k for k, r in schema.items() if r.get("enum")]
    for e in enum_fields:
        if e in data and data[e] not in schema[e].get("enum", None):
            errors.append(f"'{e}' must be one of {schema[e]['enum']}, got {data[e]}")

    return {"passed": not errors, "errors": errors}
