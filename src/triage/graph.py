"""The intake agent as a LangGraph graph.

    START -> retrieve -> classify --(confidence < 0.6)--> ask_question -> finalize -> END
                                 \\----------(otherwise)------------------^

LangGraph in one paragraph: a graph is a set of *nodes* (plain Python
functions) joined by *edges*. All nodes share one *state* dict; each node
reads what it needs from the state and returns only the keys it adds or
changes. A *conditional edge* is a function that looks at the state and
returns the name of the next node. Later phases add more nodes (safety,
duplicates, routing) to this same graph.

Usage:  python -m triage.graph   # prints the graph as a Mermaid diagram
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from triage import config
from triage.intake import (IntakeResult, LLMChoice, choose, compute_confidence,
                           fallback_question, write_question)
from triage.llm import LLMClient, LLMError
from triage.vectorstore import Candidate, retrieve


class IntakeState(TypedDict, total=False):
    complaint: str                 # input
    candidates: list[Candidate]    # set by retrieve
    choice: LLMChoice | None       # set by classify (None if the LLM failed twice)
    error: str | None              # set by classify when the LLM failed
    confidence: float              # set by classify
    question: str | None           # set by ask_question
    result: IntakeResult           # set by finalize (output)


def build_graph(llm: LLMClient, retriever=None, k: int = config.TOP_K):
    retriever = retriever or retrieve

    # --- nodes: each takes the state, returns the keys it sets ---------------------

    def retrieve_node(state: IntakeState) -> dict:
        return {"candidates": retriever(state["complaint"], k)}

    def classify_node(state: IntakeState) -> dict:
        try:
            out = choose(state["complaint"], state["candidates"], llm)
        except LLMError as err:
            # Graceful degradation: finalize falls back to the top retrieval match.
            return {"choice": None, "error": str(err), "confidence": 0.0}
        return {"choice": out, "error": None, "confidence": compute_confidence(out.choice - 1)}

    def ask_question_node(state: IntakeState) -> dict:
        cands, choice = state["candidates"], state["choice"]
        if choice is None or choice.choice == 1:
            a, b = cands[0], cands[1]
        else:  # we're unsure because the LLM overruled retrieval: ask about those two
            a, b = cands[choice.choice - 1], cands[0]
        if choice is None:  # the LLM is already failing; don't spend another call on it
            return {"question": fallback_question(a, b)}
        return {"question": write_question(state["complaint"], a, b, llm)}

    def finalize_node(state: IntakeState) -> dict:
        cands, choice = state["candidates"], state["choice"]
        chosen = cands[choice.choice - 1] if choice else cands[0]
        return {"result": IntakeResult(
            request_type=chosen.request_type,
            division=chosen.division,  # from our catalogue, not from the LLM
            confidence=state["confidence"],
            llm_confidence=choice.confidence if choice else None,
            reason=choice.reason if choice else f"LLM failed ({state['error']}); fell back to top retrieval match.",
            clarifying_question=state.get("question"),
            candidates=[c.request_type for c in cands],
        )}

    # --- conditional edge: after classify, do we need to ask? ----------------------

    def route_after_classify(state: IntakeState) -> str:
        return "ask_question" if state["confidence"] < config.CLARIFY_THRESHOLD else "finalize"

    # --- wire it up ----------------------------------------------------------------

    g = StateGraph(IntakeState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("classify", classify_node)
    g.add_node("ask_question", ask_question_node)
    g.add_node("finalize", finalize_node)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "classify")
    g.add_conditional_edges("classify", route_after_classify, ["ask_question", "finalize"])
    g.add_edge("ask_question", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


if __name__ == "__main__":
    # No LLM call happens when drawing, so a placeholder object is fine.
    print(build_graph(llm=object()).get_graph().draw_mermaid())
