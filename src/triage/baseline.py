"""Deliberately dumb keyword baseline, so we can tell whether RAG actually helps.

Each request type gets a bag of keywords from the same text RAG sees
(name + description + examples). A complaint is scored by how many of its
words appear in each bag. Ties go to the more common request type
(a sensible prior: most complaints are about common things).
"""

import re

from triage.catalog import CatalogEntry

STOPWORDS = set("""
a an the and or but if of to in on at by for with from up down out over under is are was
were be been being it its this that these those i me my we our you your he she they them
their his her there here what which who when where why how not no can could would should
will just so very too all any some has have had do does did get got im ive dont its it's
""".split())


def tokenize(text: str) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    # crude stemming: drop a trailing "s" so "bins" matches "bin"
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS}


class KeywordBaseline:
    def __init__(self, entries: list[CatalogEntry]):
        # Sort by volume once so Python's stable sort breaks score ties by popularity.
        self.entries = sorted(entries, key=lambda e: -e.yearly_volume)
        self.keywords = {e.request_type: tokenize(e.to_document()) for e in self.entries}

    def rank(self, complaint: str, k: int = 5) -> list[str]:
        words = tokenize(complaint)
        scored = [(len(words & self.keywords[e.request_type]), e.request_type) for e in self.entries]
        scored.sort(key=lambda pair: -pair[0])
        return [name for _, name in scored[:k]]
