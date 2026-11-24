"""Fill in missing catalogue descriptions/examples with the LLM.

Usage:  python -m triage.describe_catalog

Only touches entries with an empty description, and marks them
generated=True / reviewed=False so a human knows to check them.
"""

from pydantic import BaseModel, Field

from triage.catalog import load_catalog, save_catalog
from triage.llm import LLMClient

SYSTEM = (
    "You write plain-language help text for Toronto's 311 service. "
    "Reply with ONLY a JSON object."
)

PROMPT = """City request type: "{name}" (handled by {division} / {section}).

Write:
- "description": 1-2 plain-language sentences a resident would understand, saying
  what problem this type covers (and what makes it different from similar types).
- "examples": exactly 3 short ways a resident might describe this problem in their
  own words (casual, first person, no City jargon).

JSON keys: description, examples"""


class Description(BaseModel):
    description: str
    examples: list[str] = Field(min_length=3, max_length=3)


def main() -> None:
    entries = load_catalog()
    todo = [e for e in entries if not e.description]
    print(f"{len(todo)} entries need descriptions")
    llm = LLMClient()
    for e in todo:
        out = llm.complete_json(
            SYSTEM,
            PROMPT.format(name=e.request_type, division=e.division, section=e.section),
            Description,
        )
        e.description, e.examples = out.description, out.examples
        e.generated, e.reviewed = True, False
        print(f"  - {e.request_type}")
        save_catalog(entries)  # save as we go so a crash doesn't lose work


if __name__ == "__main__":
    main()
