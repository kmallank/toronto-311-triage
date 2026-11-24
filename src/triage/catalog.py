"""The request-type catalogue: the knowledge base the intake agent retrieves from."""

import json
from pathlib import Path

from pydantic import BaseModel, Field

from triage.config import CATALOG_PATH


class CatalogEntry(BaseModel):
    request_type: str                 # exact City label, e.g. "Road Pothole / Road Damage"
    division: str                     # e.g. "Transportation Services"
    section: str                      # sub-unit inside the division, e.g. "Road Operations"
    yearly_volume: int                # avg requests per year in the source data
    description: str = ""             # plain-language, 1-2 sentences
    examples: list[str] = Field(default_factory=list)  # how a resident might say it
    generated: bool = False           # True = description/examples written by an LLM
    reviewed: bool = False            # flip to True once a human has checked them

    def to_document(self) -> str:
        """Text we embed for retrieval: name + description + example phrasings.

        Including resident-style examples matters: complaints are written in
        everyday words ("my bin lid snapped"), not City jargon.
        """
        examples = " | ".join(self.examples)
        return f"{self.request_type}. {self.description} Examples: {examples}"


def load_catalog(path: Path = CATALOG_PATH) -> list[CatalogEntry]:
    with open(path, encoding="utf-8") as f:
        return [CatalogEntry(**item) for item in json.load(f)]


def save_catalog(entries: list[CatalogEntry], path: Path = CATALOG_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([e.model_dump() for e in entries], f, indent=2, ensure_ascii=False)
        f.write("\n")
