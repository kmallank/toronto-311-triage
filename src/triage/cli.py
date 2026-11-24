"""Run one complaint through the intake agent.

Usage:
  python -m triage.cli "there's a huge pothole on Queen St"
  python -m triage.cli --retrieval-only "..."   # no LLM / API key needed
"""

import argparse

from triage.intake import classify
from triage.vectorstore import retrieve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("complaint")
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    print("Retrieved candidates:")
    for c in retrieve(args.complaint, k=5):
        print(f"  {c.score:.3f}  {c.request_type}  [{c.division}]")

    if not args.retrieval_only:
        result = classify(args.complaint)
        print("\nIntake agent result:")
        print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
