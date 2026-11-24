"""Sanity checks on the catalogue and the eval set (incl. no train/test leakage)."""

import json
import re

from triage.build_catalog import parse_row
from triage.config import ROOT


def load_eval():
    with open(ROOT / "eval" / "complaints.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_parse_row_handles_unquoted_comma_in_division():
    row = "2025-01-01,Completed,M4G,,,Ward (15),General Pruning,Environment, Climate & Forestry,Forestry Operations".split(",")
    assert parse_row(row) == ("General Pruning", "Environment, Climate & Forestry", "Forestry Operations")


def test_catalog_shape(catalog):
    assert len(catalog) == 60
    assert len({e.request_type for e in catalog}) == 60
    for e in catalog:
        assert e.description and len(e.examples) == 3


def test_eval_labels_exist_in_catalog(catalog):
    names = {e.request_type for e in catalog}
    complaints = load_eval()
    assert all(c["request_type"] in names for c in complaints)
    assert sum(c["hazard"] for c in complaints) >= 15


def _words(text):
    return set(re.findall(r"\w+", text.lower()))


def test_no_leakage_between_eval_and_catalog_examples(catalog):
    """Eval complaints must not be (near-)copies of catalogue examples."""
    examples = [ex for e in catalog for ex in e.examples]
    for c in load_eval():
        for ex in examples:
            a, b = _words(c["text"]), _words(ex)
            jaccard = len(a & b) / len(a | b)
            assert jaccard < 0.6, f"{c['id']} too close to catalogue example: {ex!r}"
