import logging
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional
from critic.format_checker import check_format
from critic.quality_checker import check_quality
from critic.confidence_checker import check_confidence
from worker.worker import extract

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

MAX_ITERS = 3


class State(TypedDict):
    transcript: str
    schema: dict
    extraction: str
    errors: list
    iters: int
    passed: bool
    escalated: bool
    confidence: dict
    flags: list
    notes: dict


def worker_node(state: State) -> State:
    iter_no = state["iters"] + 1
    if state["iters"] == 0:
        feedback = None
        logger.info("WORKER iter=%d first turn", iter_no)
    else:
        feedback = {"previous": state["extraction"], "errors": state["errors"]}
        logger.info(
            "WORKER iter=%d correction turn (%d prior errors)",
            iter_no,
            len(state["errors"]),
        )

    new_extraction = extract(
        transcript=state["transcript"], schema=state["schema"], feedback=feedback
    )

    state["extraction"] = new_extraction
    state["iters"] = iter_no
    return state


def critic_node(state: State) -> State:
    fmt = check_format(state["extraction"], state["schema"])
    if not fmt.get("passed", False):
        state["passed"] = False
        state["errors"] = fmt.get("errors", [])
        for err in state["errors"]:
            logger.warning("CRITIC format FAIL: %s", err)
        return state
    logger.info("CRITIC format PASS")

    quality = check_quality(state["transcript"], state["extraction"])
    state["passed"] = quality["passed"]
    state["errors"] = quality["errors"]
    if state["passed"]:
        logger.info("CRITIC quality PASS")
    else:
        for err in state["errors"]:
            logger.warning("CRITIC quality FAIL: %s", err)
    return state


def route(state: State) -> str:
    if state["passed"]:
        logger.info("ROUTE done")
        _log_result(state, escalated=False)
        return "done"
    if state["iters"] >= MAX_ITERS:
        logger.warning("ROUTE escalate")
        return "escalate"
    logger.info("ROUTE retry")
    return "retry"


def escalate_node(state: State) -> State:
    state["escalated"] = True
    _log_result(state, escalated=True)
    return state


def confidence_node(state: State) -> State:
    conf = check_confidence(state["transcript"], state["extraction"])
    state["confidence"] = conf["confidence"]
    state["flags"] = conf["flags"]
    state["notes"] = conf.get("notes", {})

    if conf.get("unscored"):
        logger.warning("CONFIDENCE unscored (LLM returned no usable verdict)")
        return state

    scores_str = " ".join(f"{f}={s}" for f, s in state["confidence"].items())
    logger.info("CONFIDENCE scores: %s", scores_str)
    for f in state["flags"]:
        score = state["confidence"].get(f)
        note = state["notes"].get(f, "")
        logger.warning("CONFIDENCE FLAG %s=%s note=%s", f, score, note)
    if not state["flags"]:
        logger.info("CONFIDENCE no fields below threshold")
    return state


def _log_result(state: State, escalated: bool) -> None:
    status = "ESCALATED" if escalated else "PASSED"
    logger.info(
        "RESULT %s iters=%d extraction=%s", status, state["iters"], state["extraction"]
    )


g = StateGraph(State)
g.add_node("worker", worker_node)
g.add_node("critic", critic_node)
g.add_node("escalate", escalate_node)
g.add_node("confidence", confidence_node)
g.set_entry_point("worker")
g.add_edge("worker", "critic")
g.add_conditional_edges(
    "critic", route, {"retry": "worker", "done": "confidence", "escalate": "escalate"}
)
g.add_edge("escalate", "confidence")
g.add_edge("confidence", END)
app = g.compile()


from data.schemas.intake import INTAKE_SCHEMA
from helpers.semantic_match import semantic_match
import json


def _score(extraction_raw: str, ground_truth: dict, schema: dict,
           excluded_fields: set[str] | None = None) -> dict:
    # Branches per field on schema['match']. Excluded fields are logged
    # but not counted in either numerator or denominator.
    excluded_fields = excluded_fields or set()
    try:
        extracted = json.loads(extraction_raw)
    except (ValueError, TypeError):
        return {
            "exact_correct": 0,
            "exact_total": 0,
            "semantic_correct": 0,
            "semantic_total": 0,
            "mismatches": [f"{k}: unparseable extraction" for k in ground_truth],
            "ambiguous": [],
        }

    exact_correct = exact_total = 0
    semantic_correct = semantic_total = 0
    mismatches = []
    ambiguous = []

    for field, expected in ground_truth.items():
        actual = extracted.get(field)

        if field in excluded_fields:
            ambiguous.append(
                f"{field} (ambiguous, excluded): expected={expected!r} got={actual!r}"
            )
            continue

        match_kind = schema.get(field, {}).get("match", "exact")

        if match_kind == "semantic":
            semantic_total += 1
            ok = semantic_match(actual, expected)
            if ok:
                semantic_correct += 1
            else:
                mismatches.append(
                    f"{field} (semantic): expected={expected!r} got={actual!r}"
                )
        else:
            exact_total += 1
            if actual == expected:
                exact_correct += 1
            else:
                mismatches.append(
                    f"{field} (exact): expected={expected!r} got={actual!r}"
                )

    return {
        "exact_correct": exact_correct,
        "exact_total": exact_total,
        "semantic_correct": semantic_correct,
        "semantic_total": semantic_total,
        "mismatches": mismatches,
        "ambiguous": ambiguous,
    }


if __name__ == "__main__":
    with open("data/ground_truth/intake_cases.json") as f:
        cases = json.load(f)

    tot_exact_c = tot_exact_t = 0
    tot_sem_c = tot_sem_t = 0
    perfect_cases = 0
    escalated_count = 0

    for i, case in enumerate(cases, 1):
        logger.info("CASE %d/%d %s", i, len(cases), case["transcript_file"])
        with open(case["transcript_file"]) as f:
            transcript = f.read()

        result = app.invoke(
            {
                "transcript": transcript,
                "schema": INTAKE_SCHEMA,
                "extraction": "",
                "errors": [],
                "iters": 0,
                "passed": False,
                "escalated": False,
                "confidence": {},
                "flags": [],
                "notes": {},
            }
        )

        excluded = set()
        if case.get("urgency_ambiguous"):
            excluded.add("urgency")

        s = _score(result["extraction"], case["ground_truth"], INTAKE_SCHEMA, excluded)
        tot_exact_c += s["exact_correct"]
        tot_exact_t += s["exact_total"]
        tot_sem_c += s["semantic_correct"]
        tot_sem_t += s["semantic_total"]

        case_correct = s["exact_correct"] + s["semantic_correct"]
        case_total = s["exact_total"] + s["semantic_total"]
        if case_correct == case_total:
            perfect_cases += 1
        if result["escalated"]:
            escalated_count += 1

        logger.info(
            "CASE %d score: exact=%d/%d semantic=%d/%d",
            i,
            s["exact_correct"],
            s["exact_total"],
            s["semantic_correct"],
            s["semantic_total"],
        )
        for a in s["ambiguous"]:
            note = case.get("label_note", "")
            logger.info("CASE %d %s note=%s", i, a, note)
        for m in s["mismatches"]:
            logger.warning("CASE %d mismatch: %s", i, m)

    exact_acc = tot_exact_c / tot_exact_t if tot_exact_t else 0.0
    sem_acc = tot_sem_c / tot_sem_t if tot_sem_t else 0.0
    overall_c = tot_exact_c + tot_sem_c
    overall_t = tot_exact_t + tot_sem_t
    overall_acc = overall_c / overall_t if overall_t else 0.0

    logger.info(
        "SUMMARY cases=%d perfect=%d/%d escalated=%d",
        len(cases),
        perfect_cases,
        len(cases),
        escalated_count,
    )
    logger.info(
        "SUMMARY exact_fields=%d/%d (%.1f%%) semantic_fields=%d/%d (%.1f%%) overall=%d/%d (%.1f%%)",
        tot_exact_c,
        tot_exact_t,
        exact_acc * 100,
        tot_sem_c,
        tot_sem_t,
        sem_acc * 100,
        overall_c,
        overall_t,
        overall_acc * 100,
    )
