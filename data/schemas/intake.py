# Intake call extraction schema. Kept as Python so field types stay as
# real type objects. "match" tells the scorer which matcher to use; the
# default is "exact".

INTAKE_SCHEMA = {
    "caller_name":     {"type": str,          "required": True,  "match": "exact"},
    "phone_number":    {"type": str,          "required": True,  "match": "exact"},
    "urgency":         {"type": str,          "required": True,
                        "enum": ["emergency", "soon", "routine"], "match": "exact"},
    "service_address": {"type": str,          "required": False, "match": "exact"},
    "reason_for_call": {"type": str,          "required": True,  "match": "semantic"},
    "quoted_amount":   {"type": (int, float), "required": False, "match": "exact"},
}
