"""Output schema + intake-agent guard rails, tested with a fake LLM (no API key needed)."""

import json

import pytest
from pydantic import ValidationError

from triage.intake import IntakeResult, LLMChoice, classify
from triage.llm import LLMClient, extract_json
from triage.vectorstore import Candidate

CANDIDATES = [
    Candidate("Road Pothole / Road Damage", "Transportation Services", "pothole", 0.6),
    Candidate("Road - Sinking", "Transportation Services", "sinking road", 0.5),
    Candidate("Clean up Debris on Road", "Transportation Services", "debris", 0.4),
    Candidate("Damaged Concrete Sidewalk", "Transportation Services", "sidewalk", 0.3),
    Candidate("Catch Basin - Blocked / Flooding", "Transportation Services", "drain", 0.2),
]


def fake_retriever(query, k):
    return CANDIDATES[:k]


class FakeLLM(LLMClient):
    """Returns canned replies in order, so we can test parsing + retry logic."""
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0
        self.prompts = []

    def complete(self, system, user, max_tokens=500):
        self.calls += 1
        self.prompts.append(user)
        return self.replies.pop(0)


def reply(**kw) -> str:
    """A classifier reply."""
    base = {"choice": 1, "confidence": 0.9, "reason": "pothole mentioned", "clarifying_question": None}
    return json.dumps({**base, **kw})


def question(text="Is it a hole, or has the road sunk down?") -> str:
    """A question-writer reply."""
    return json.dumps({"question": text})


# --- schema --------------------------------------------------------------------

def test_valid_result():
    r = IntakeResult(request_type="X", division="Y", confidence=0.8, reason="r", candidates=["X"])
    assert r.clarifying_question is None


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_confidence_must_be_between_0_and_1(bad):
    with pytest.raises(ValidationError):
        IntakeResult(request_type="X", division="Y", confidence=bad, reason="r",
                     clarifying_question="?", candidates=["X"])


def test_low_confidence_requires_clarifying_question():
    with pytest.raises(ValidationError):
        IntakeResult(request_type="X", division="Y", confidence=0.3, reason="r", candidates=["X"])


def test_llm_choice_must_be_in_candidate_range():
    with pytest.raises(ValidationError):
        LLMChoice(choice=6, confidence=0.9, reason="r")
    with pytest.raises(ValidationError):
        LLMChoice(choice=0, confidence=0.9, reason="r")


def test_extract_json_handles_code_fences():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}


# --- agent behaviour -------------------------------------------------------------

def test_agent_maps_choice_to_catalogue_type_and_division():
    r = classify("pothole!", llm=FakeLLM(reply(choice=2)), retriever=fake_retriever)
    assert r.request_type == "Road - Sinking"
    assert r.division == "Transportation Services"
    assert r.candidates == [c.request_type for c in CANDIDATES]


def test_agent_retries_once_on_invented_category():
    llm = FakeLLM(reply(choice=9), reply(choice=1))  # 9 doesn't exist -> retry
    r = classify("pothole", llm=llm, retriever=fake_retriever)
    assert llm.calls == 2
    assert r.request_type == "Road Pothole / Road Damage"


def test_agent_falls_back_to_retrieval_when_llm_keeps_failing():
    llm = FakeLLM("not json at all", reply(choice=42))
    r = classify("pothole", llm=llm, retriever=fake_retriever)
    assert r.request_type == CANDIDATES[0].request_type
    assert r.confidence == 0.0 and r.clarifying_question


# --- evidence-based confidence + the ask_question branch ---------------------------

def test_agreeing_with_retrieval_gives_high_confidence_and_no_question():
    llm = FakeLLM(reply(choice=1, confidence=0.3))
    r = classify("pothole", llm=llm, retriever=fake_retriever)
    assert r.confidence == 0.9          # computed, not the LLM's 0.3
    assert r.llm_confidence == 0.3      # but still recorded
    assert r.clarifying_question is None
    assert llm.calls == 1               # confident -> graph skips ask_question


def test_picking_second_candidate_gives_medium_confidence():
    llm = FakeLLM(reply(choice=2))
    r = classify("pothole", llm=llm, retriever=fake_retriever)
    assert r.confidence == 0.7
    assert r.clarifying_question is None
    assert llm.calls == 1


def test_overruling_retrieval_by_far_routes_to_ask_question():
    llm = FakeLLM(reply(choice=4, confidence=1.0), question())
    r = classify("pothole", llm=llm, retriever=fake_retriever)
    assert r.confidence == 0.4          # LLM said 1.0, evidence says unsure
    assert r.request_type == "Damaged Concrete Sidewalk"
    assert r.clarifying_question == "Is it a hole, or has the road sunk down?"
    assert llm.calls == 2               # second call = the question writer
    # The question compares the LLM's pick with retrieval's top match.
    assert "Damaged Concrete Sidewalk" in llm.prompts[1]
    assert "Road Pothole / Road Damage" in llm.prompts[1]


def test_question_writer_failure_gets_template():
    llm = FakeLLM(reply(choice=5), "garbage", "more garbage")
    r = classify("pothole", llm=llm, retriever=fake_retriever)
    assert "Road Pothole / Road Damage" in r.clarifying_question


def test_classifier_ignores_llm_question_field():
    """The classifier's own question is not used; only ask_question writes one."""
    r = classify("pothole", llm=FakeLLM(reply(choice=1, clarifying_question="ignored?")),
                 retriever=fake_retriever)
    assert r.clarifying_question is None
