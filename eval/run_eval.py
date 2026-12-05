"""Evaluate routing accuracy: keyword baseline vs retrieval-only vs RAG intake agent.

Usage:
  python eval/run_eval.py                 # all systems (agent needs an LLM configured)
  python eval/run_eval.py --no-llm        # baseline + retrieval only
  python eval/run_eval.py --limit 20      # quick smoke run

Metrics
  top-1: the system's first answer is the labelled request type
  top-3: the label is in the system's first three answers
  top-5: label in first five. For retrieval this is the agent's ceiling:
         the LLM can only pick from these 5 candidates.
  division: the top-1 answer belongs to the right division (right department,
            even if the exact type is wrong). This is what routing needs.
    - baseline / retrieval: their own ranking
    - agent: LLM's pick, then the remaining retrieved candidates in order
  Also reported per subset (hazard, non-English) and, for the agent,
  accuracy split by confidence (is the agent's confidence meaningful?).

Writes eval/results/summary.md, summary.json and <system>_predictions.jsonl.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from triage import config
from triage.baseline import KeywordBaseline
from triage.catalog import load_catalog
from triage.vectorstore import retrieve

EVAL_DIR = Path(__file__).parent
RESULTS_DIR = EVAL_DIR / "results"


def load_complaints(path: Path = EVAL_DIR / "complaints.jsonl") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --- the three systems: each returns a dict with a ranked list ---------------

def run_baseline(complaints, baseline):
    return [{"ranked": baseline.rank(c["text"], k=5)} for c in complaints]


def run_retrieval(complaints):
    return [{"ranked": [x.request_type for x in retrieve(c["text"], k=5)]} for c in complaints]


def run_agent(complaints):
    from triage.intake import classify  # imported here so --no-llm never needs an API key
    from triage.llm import LLMClient

    llm = LLMClient()
    out = []
    for i, c in enumerate(complaints, 1):
        r = classify(c["text"], llm=llm)
        rest = [name for name in r.candidates if name != r.request_type]
        out.append({
            "ranked": [r.request_type] + rest,
            "confidence": r.confidence,
            "llm_confidence": r.llm_confidence,
            "clarifying_question": r.clarifying_question,
            "reason": r.reason,
        })
        print(f"  agent {i}/{len(complaints)}", end="\r")
    print()
    return out


# --- metrics -----------------------------------------------------------------

def accuracy(complaints, preds, k, subset=lambda c: True) -> tuple[float, int]:
    pairs = [(c, p) for c, p in zip(complaints, preds) if subset(c)]
    if not pairs:
        return 0.0, 0
    hits = sum(c["request_type"] in p["ranked"][:k] for c, p in pairs)
    return round(hits / len(pairs), 3), len(pairs)


def division_accuracy(complaints, preds, division_of, subset=lambda c: True) -> float:
    pairs = [(c, p) for c, p in zip(complaints, preds) if subset(c)]
    hits = sum(division_of[p["ranked"][0]] == c["division"] for c, p in pairs)
    return round(hits / len(pairs), 3) if pairs else 0.0


def top_confusions(complaints, preds, n=10) -> list[tuple[str, str, int]]:
    errors = Counter(
        (c["request_type"], p["ranked"][0])
        for c, p in zip(complaints, preds) if p["ranked"][0] != c["request_type"]
    )
    return [(true, pred, count) for (true, pred), count in errors.most_common(n)]


def confidence_report(complaints, preds) -> dict:
    """Is confidence meaningful? A useful score has higher accuracy at higher
    levels, and the clarifying questions it triggers land on the mistakes."""
    levels = {}
    for c, p in zip(complaints, preds):
        level = levels.setdefault(str(p["confidence"]), {"n": 0, "correct": 0})
        level["n"] += 1
        level["correct"] += c["request_type"] == p["ranked"][0]
    for level in levels.values():
        level["top1"] = round(level.pop("correct") / level["n"], 3)

    asked = [(c, p) for c, p in zip(complaints, preds) if p["confidence"] < config.CLARIFY_THRESHOLD]
    errors = sum(c["request_type"] != p["ranked"][0] for c, p in zip(complaints, preds))
    return {
        "by_level": dict(sorted(levels.items(), reverse=True)),
        "questions_asked": len(asked),
        "errors_total": errors,
        "errors_caught_by_question": sum(c["request_type"] != p["ranked"][0] for c, p in asked),
    }


SUBSETS = {
    "all": lambda c: True,
    "english": lambda c: c["lang"] == "en",
    "hazard": lambda c: c["hazard"],
    "non_english": lambda c: c["lang"] != "en",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true", help="skip the RAG agent")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    complaints = load_complaints()[: args.limit]
    catalog = load_catalog()
    division_of = {e.request_type: e.division for e in catalog}
    print(f"{len(complaints)} complaints, {len(catalog)} request types")

    systems = {
        "keyword_baseline": lambda: run_baseline(complaints, KeywordBaseline(catalog)),
        "retrieval_only": lambda: run_retrieval(complaints),
    }
    if not args.no_llm:
        systems["rag_agent"] = lambda: run_agent(complaints)

    RESULTS_DIR.mkdir(exist_ok=True)
    summary = {"n": len(complaints), "embed_model": config.EMBED_MODEL, "llm": None if args.no_llm else f"{config.LLM_PROVIDER}:{config.LLM_MODEL}",
               "systems": {}}

    for name, run in systems.items():
        print(f"Running {name} ...")
        start = time.time()
        preds = run()
        result = {"seconds": round(time.time() - start, 1)}
        for subset_name, keep in SUBSETS.items():
            top1, n = accuracy(complaints, preds, 1, keep)
            top3, _ = accuracy(complaints, preds, 3, keep)
            top5, _ = accuracy(complaints, preds, 5, keep)
            division = division_accuracy(complaints, preds, division_of, keep)
            result[subset_name] = {"n": n, "top1": top1, "top3": top3, "top5": top5, "division": division}
        result["top_confusions"] = top_confusions(complaints, preds)
        if name == "rag_agent":
            result["confidence"] = confidence_report(complaints, preds)
        summary["systems"][name] = result

        with open(RESULTS_DIR / f"{name}_predictions.jsonl", "w", encoding="utf-8") as f:
            for c, p in zip(complaints, preds):
                f.write(json.dumps({"id": c["id"], "text": c["text"], "label": c["request_type"],
                                    "correct_top1": p["ranked"][0] == c["request_type"], **p},
                                   ensure_ascii=False) + "\n")

    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    md = to_markdown(summary)
    (RESULTS_DIR / "summary.md").write_text(md)
    print("\n" + md)


def to_markdown(summary: dict) -> str:
    lines = [f"# Routing accuracy ({summary['n']} complaints)", "",
             f"Embedding model: `{summary['embed_model']}`", ""]
    if summary["llm"]:
        lines += [f"LLM: `{summary['llm']}`", ""]
    lines += ["| system | top-1 | top-3 | top-5 | division | English top-1 | hazard top-1 | non-English top-1 | non-English top-5 | time (s) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in summary["systems"].items():
        lines.append(f"| {name} | {r['all']['top1']:.1%} | {r['all']['top3']:.1%} | "
                     f"{r['all']['top5']:.1%} | {r['all']['division']:.1%} | {r['english']['top1']:.1%} | "
                     f"{r['hazard']['top1']:.1%} (n={r['hazard']['n']}) | "
                     f"{r['non_english']['top1']:.1%} (n={r['non_english']['n']}) | "
                     f"{r['non_english']['top5']:.1%} | {r['seconds']} |")
    for name, r in summary["systems"].items():
        lines += ["", f"## Most common mistakes: {name}", "", "| true type | predicted | count |", "|---|---|---|"]
        lines += [f"| {t} | {p} | {n} |" for t, p, n in r["top_confusions"]]
        if "confidence" in r:
            conf = r["confidence"]
            lines += ["", f"### Confidence check: {name}", "", "| confidence | n | top-1 |", "|---|---|---|"]
            lines += [f"| {lvl} | {v['n']} | {v['top1']:.1%} |" for lvl, v in conf["by_level"].items()]
            lines += ["", f"Clarifying questions asked (confidence < {config.CLARIFY_THRESHOLD}): "
                          f"{conf['questions_asked']} of {summary['n']}. They cover "
                          f"{conf['errors_caught_by_question']} of the agent's {conf['errors_total']} mistakes."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
