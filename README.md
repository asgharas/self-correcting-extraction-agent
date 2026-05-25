# Self-correcting structured extraction agent

Pulls structured fields from messy call transcripts, verifies its own output, and flags uncertain fields for human review.

## The problem

Structured extraction from conversational transcripts is hard for a structural reason, not a prompt reason. Real transcripts contain disfluencies, interruptions, speaker overlap, mid-sentence corrections, and speech-to-text noise. These break the assumptions that single-prompt extraction relies on.

Reported findings from extraction research place zero-shot LLM extraction in the range of roughly 88 to 89 percent on numeric fields, and only 47 to 79 percent on names and 72 to 77 percent on dates. Prompt tuning has been shown to give only marginal gains, because the failures reflect model limits rather than instruction gaps. That gap is the argument for a verification layer rather than a better single prompt.

## Architecture

**Worker (LLM).** Extracts schema fields from the transcript. Dumb on purpose. It does not judge its own work. On a retry it receives the previous attempt and the specific errors a critic raised, and is asked to fix only those errors.

**Critic, three parts.** Loosely adapted from DeepSeek's reward-model design (Format, Quality, Accuracy).

1. *Format check.* Rule-based, pure Python, no LLM. Valid JSON, required fields present, correct types, valid enum values, no hallucinated keys. Deterministic by construction.
2. *Quality check.* LLM-based. Faithfulness and internal consistency. Catches hallucinations (a value not stated anywhere in the transcript), contradictions, and unfaithful summaries.
3. *Accuracy / Confidence layer (LLM).* See below. Scores per-field confidence after the loop converges.

**Confidence layer.** Runs once, after the loop. Scores per-field confidence and flags fields below threshold (0.7) for human review. It does not gate the loop. Some uncertainty is irreducible: retrying cannot fix a genuinely ambiguous source. The confidence layer separates "the model can fix this" from "a human has to decide."

**Orchestration.** LangGraph StateGraph. Worker and critic as nodes. A conditional edge routes the state to retry, done, or escalate. Hard cap of three iterations. The escalate path emits the best attempt with its flags, rather than looping forever or pretending the output passed.

The key design principle: some problems are fixable (retry the worker with specific feedback) and some are only flaggable (human review). The system separates the two.

## Evaluation methodology

Per-field scoring branches on a `match` key in the schema:

- *Exact-match fields* (name, phone, urgency enum, address, amount): string or value equality.
- *Semantic-match fields* (the free-text `reason_for_call`): an LLM judges whether the extracted phrase and ground truth describe the same underlying issue. Leading verbs, articles, and possessives are ignored. Critical qualifiers are not (a "quote request" is not the same as "the service itself"; "no heat with an infant" is not the same as "no heat"). The judge fails closed on LLM error (returns no match), so a broken judge can never silently inflate the score.

### Ambiguity exclusion rule

Some urgency calls have no objectively correct answer. Rule, applied evenly before any run:

- **Excluded from the hard count**: soft urgency calls with no in-transcript conflict, where "soon" and "routine" are both defensible. Cases 2 ("AC not cooling, warm but not unbearable, this week would be good"), 7 ("thermostat unresponsive, this week is fine"), 8 ("duct cleaning quote with no urgency expressed").
- **Counted normally**: in-transcript conflict between facts and stated urgency. Case 6 (active ceiling leak, caller says no rush) is in this category and stays in the hard count.

Excluded urgency disagreements are still logged per case so the disagreement stays visible. They do not count toward numerator or denominator.

## Results

Numbers are the observed window across 5 runs under the final ambiguity rule.

**Objective fields** (name, phone, urgency enum, address, amount): 95.7 to 97.9 percent exact match (45/47 to 46/47), including the hard cases the test set was designed to probe.

- Mid-sentence amount correction: caller says "fifteen thirty, sorry, thirty-five"; the system extracts `1535`.
- Two phone numbers: picks the callback cell over the rejected office line.
- Legitimately absent address: returns `null` rather than guessing.
- Amount given as a range: extracts the agreed figure, not the bracket.

**Free-text reason field** (judged by semantic match against ground truth): 80 to 100 percent across the same 5 runs (8/10 to 10/10). The lower end is informative, not bad: the judge correctly fails matches that drop critical information. It rejects `"heat's out completely"` against ground truth `"no heat and an infant in the house"` because the dropped qualifier is exactly what makes the call an emergency. It rejects `"duct cleaning"` against `"request for a quote on duct cleaning"` because a quote request is not the same as the service.

**Errors concentrate in the subjective urgency field.** Case 6 is the only urgency miss in the hard count (after the ambiguity rule). It is a genuine model error on an in-transcript conflict: active ceiling leak, caller says no rush. The confidence layer correctly flags it at 0.3 to 0.4.

**Critic non-determinism is real and is exactly why the confidence layer exists.** On case 6 across runs, the quality critic sometimes rejects the extraction and triggers the loop (which then escalates honestly after three iterations), and sometimes passes it on the first try. Same transcript, different verdict. The confidence layer flags it in both cases. Binary pass/fail verification is not enough on subjective fields; the confidence backstop is. This is one of the more useful findings the test set produced.

**Self-correction loop is exercised separately, not always in batch.** When the critic rejects, the worker receives the specific reason and corrects. One observed loop on case 6 ran three iterations, alternated between `routine` and `emergency`, and escalated as the honest "best attempt" rather than pretending it converged. The escalation path is a feature: some problems should not loop forever.

### Key finding: bigger model does not help

Swapping the worker and critics from DeepSeek V4-Flash to V4-Pro produced no objective accuracy gain. It shifted which subjective calls disagreed with the labels within run-to-run noise. It did not improve conflict detection at the critic stage. The conclusion is that quality here is bounded by the inherent ambiguity of subjective fields, not by model capability, which is why the architecture flags ambiguity for human review instead of escalating to a larger model. Reverted to Flash for cost efficiency (output around \$0.28 per 1M tokens).

## Limitations

- Test transcripts are synthetic, authored to embed known ground-truth values. Real calls with ASR noise and accents would be harder. Synthetic data generated by the same model family that extracts it can be artificially easy.
- The confidence layer flags in-transcript conflicts, not all subjective disagreements. A transcript that is internally consistent but that a human would label differently will not be flagged, because there is no signal of uncertainty to detect.
- Evaluated on a 10-case set. Numbers wobble run-to-run by a few points. Treat them as indicative, not precise. The wobble itself is reported; the architecture's value is what stays stable across runs (confidence flagging on case 6) rather than the headline percentage.

## Stack

Python. DeepSeek V4-Flash via the OpenAI-compatible SDK. LangGraph for orchestration.

## Running it

```bash
cp .env.example .env
# fill in DEEPSEEK_API_KEY in .env

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 main.py
```

`main.py` runs the full benchmark over `data/ground_truth/intake_cases.json` and prints a labeled trace per case (WORKER, CRITIC, ROUTE, RESULT, CONFIDENCE, CASE), then a SUMMARY line with exact-field, semantic-field, and overall accuracy.
