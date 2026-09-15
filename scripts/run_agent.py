"""Run the agent on one message.

    python scripts/run_agent.py "my delivery never turned up and it's the 3rd time"
    python scripts/run_agent.py --case-id t622859_m0        # a real corpus case
    python scripts/run_agent.py "..." --json                # machine-readable

This is the thing to point at when someone asks what the system does.
"""

import argparse
import json
from pathlib import Path

import joblib
import yaml

from src.agent import SupportAgent
from src.data.cases import case_from_message
from src.escalation import AUTO, EscalationPolicy
from src.llm.client import LLM
from src.retrieval.index import Retriever

CASES = Path("data/processed/cases.jsonl")
MODEL = Path("outputs/model/intent_classifier.joblib")
CONFIG = Path("configs/model.yaml")


def load_agent():
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if not MODEL.exists():
        raise SystemExit("no trained model — run scripts/train.py first")

    bundle = joblib.load(MODEL)
    with CASES.open(encoding="utf-8") as fh:
        corpus = [json.loads(line) for line in fh]

    return SupportAgent(
        bundle["models"][bundle["selected"]],
        Retriever(corpus, top_k=settings["retrieval"]["top_k"]),
        EscalationPolicy(settings["escalation"]),
        LLM(),
        settings["generation"],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("message", nargs="?", help="customer message to handle")
    ap.add_argument("--case-id", help="run a real case from the corpus instead")
    ap.add_argument("--json", action="store_true", help="print raw JSON only")
    args = ap.parse_args()

    if args.case_id:
        with CASES.open(encoding="utf-8") as fh:
            case = next(
                (json.loads(line) for line in fh
                 if json.loads(line)["case_id"] == args.case_id),
                None,
            )
        if case is None:
            raise SystemExit(f"no case {args.case_id!r}")
    elif args.message:
        case = case_from_message(args.message)
    else:
        raise SystemExit("give a message or --case-id")

    result = load_agent().handle(case)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print(f"\nmessage        {result['message']}")
    print(f"intent         {result['intent']}  (confidence {result['intent_confidence']:.2f})")
    print(f"decision       {result['decision']}")
    if result["reason"]:
        for reason in result["reasons"]:
            print(f"  because      {reason}")
    if result["reply"]:
        label = "draft (for human)" if result["decision"] != AUTO else "reply"
        print(f"\n{label}\n  {result['reply']}")
    print(f"\ngrounded       {result['grounded']}")
    print(f"evidence       {len(result['evidence'])} historical replies, "
          f"best similarity {result['retrieval_similarity']:.2f}")
    for item in result["evidence"][:3]:
        print(f"  - {item['case_id']}  {item['similarity']:.2f}")


if __name__ == "__main__":
    main()
