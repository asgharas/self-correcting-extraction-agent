# Synthetic transcript generator. Writes one transcript per record in
# GROUND_TRUTH and a manifest at data/ground_truth/intake_cases.json.
import json, os, random
from client.client import client

GROUND_TRUTH = [
    {"caller_name": "Dana Reyes", "phone_number": "555-0199",
     "urgency": "routine", "quoted_amount": 1535,
     "_difficulty": "amount stated with a mid-sentence self-correction"},
    {"caller_name": "Mike Tran", "phone_number": "555-0123",
     "urgency": "emergency", "quoted_amount": None,
     "_difficulty": "situation is urgent but caller is casual about timing"},
]

GEN_SYSTEM = """You write realistic customer service phone call transcripts.
Given a set of facts, write a SHORT transcript (4-8 lines) where a caller naturally conveys those facts to a service company agent.

Rules:
- Natural messy speech: a filler word, maybe one self-correction, occasional interruption.
- Do NOT list the facts. Embed them in conversation the way a real person speaks.
- Include the difficulty described, if any.
- Output ONLY the transcript text. No labels, no JSON, no commentary."""

def make_transcript(record: dict) -> str:
    facts = {k: v for k, v in record.items() if not k.startswith("_")}
    difficulty = record.get("_difficulty", "none")
    user = (f"Facts to convey:\n{json.dumps(facts)}\n\n"
            f"Difficulty to include: {difficulty}\n\nWrite the transcript.")
    resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[{"role": "system", "content": GEN_SYSTEM},
                  {"role": "user", "content": user}],
        temperature=0.8,  # high on purpose; we want variety, not determinism
    )
    return resp.choices[0].message.content.strip()

def main():
    os.makedirs("data/transcripts", exist_ok=True)
    os.makedirs("data/ground_truth", exist_ok=True)
    cases = []
    for i, record in enumerate(GROUND_TRUTH, 1):
        transcript = make_transcript(record)
        tpath = f"data/transcripts/intake_{i:03d}.txt"
        with open(tpath, "w") as f:
            f.write(transcript)
        cases.append({"id": f"intake_{i:03d}",
                      "transcript_file": tpath,
                      "ground_truth": {k: v for k, v in record.items()
                                       if not k.startswith("_")}})
        print(f"wrote {tpath}")
    with open("data/ground_truth/intake_cases.json", "w") as f:
        json.dump(cases, f, indent=2)
    print(f"\nwrote {len(cases)} cases + ground_truth/intake_cases.json")

if __name__ == "__main__":
    main()