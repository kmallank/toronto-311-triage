"""Usage: python -m triage.build_index  — embed data/catalog.json into ChromaDB."""

from triage.catalog import load_catalog
from triage.config import CHROMA_DIR
from triage.vectorstore import build_index


def main() -> None:
    entries = load_catalog()
    n = build_index(entries)
    print(f"Indexed {n} request types into {CHROMA_DIR}")


if __name__ == "__main__":
    main()
