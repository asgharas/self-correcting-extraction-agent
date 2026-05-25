


def schema_to_prompt(schema: dict) -> str:
    lines = []
    for field, rules in schema.items():
        parts = [type_label(rules["type"])]
        parts.append("required" if rules.get("required") else "optional")
        if rules.get("enum"):
            parts.append(f"one of : {rules['enum']}")
        lines.append(f" - {field} ({', '.join(parts)})")
    return "\n".join(lines)



def type_label(t) -> str:
    if t is str: return 'String'
    if t in ((int, float), float, int): return 'number'
    if t is bool: return 'boolean'
    return 'value'
