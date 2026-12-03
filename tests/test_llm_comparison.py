import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))

from compare_llms import format_report, run_comparison  # noqa: E402
from llm_scoring import cited_pages, cites_correct_page, cost_usd, missing_facts, normalize  # noqa: E402

QUESTIONS = json.load(open(os.path.join(ROOT, "eval", "questions.json")))


# ---- scoring rules ----

def test_normalize_treats_hyphens_and_thousands_separators_as_equal():
    assert normalize("Gemini 3.5 Flash-Lite handles 1,000 pages") == "gemini 3.5 flash lite handles 1000 pages"


def test_pdf_ligatures_match_plain_letters():
    assert missing_facts("a con\ufb02ict between goals", [["conflict*"]]) == []


def test_every_fact_group_must_be_present():
    facts = [["lynch"], ["larson"], ["mindermann"]]
    assert missing_facts("Aengus Lynch, Caleb Larson and Soren Mindermann.", facts) == []
    assert missing_facts("Aengus Lynch and Caleb Larson.", facts) == [["mindermann"]]


def test_any_phrase_in_a_group_is_enough():
    facts = [["summit bridge", "summitbridge"]]
    assert missing_facts("It worked at SummitBridge.", facts) == []


def test_whole_words_only_unless_phrase_ends_with_star():
    assert missing_facts("It was 196 times.", [["96"]]) == [["96"]]
    assert missing_facts("The behavior generalizes across models.", [["generaliz*"]]) == []
    assert missing_facts("Nothing was found.", [["no"]]) == [["no"]]


def test_reads_citations_in_the_requested_format():
    answer = "Claude Opus 4 blackmailed (ai report.pdf, p. 1) and so did others (ai report.pdf, p.6)."
    assert cited_pages(answer) == {("ai report.pdf", 1), ("ai report.pdf", 6)}
    assert cites_correct_page(answer, [["ai report.pdf", 6]])
    assert not cites_correct_page(answer, [["ai report.pdf", 9]])


def test_cost_uses_price_per_million_tokens():
    assert cost_usd(1_000_000, 0, {"input": 0.30, "output": 2.50}) == pytest.approx(0.30)
    assert cost_usd(2_000, 400, {"input": 0.30, "output": 2.50}) == pytest.approx(0.0016)
    assert cost_usd(2_000, 400, None) is None


# ---- full comparison with fake models (no API calls) ----

def test_run_comparison_scores_each_model_on_the_same_context():
    questions = [
        {"q": "Which company?", "pages": [["ai report.pdf", 2]], "facts": [["summit bridge"]]},
        {"q": "Blackmail rate?", "pages": [["ai report.pdf", 6]], "facts": [["96"]]},
    ]
    contexts = ["context one", "context two"]
    seen = []

    def good(system, user):
        seen.append(user)
        if "Which company" in user:
            return "Summit Bridge (ai report.pdf, p. 2)", 1000, 50
        return "96% (ai report.pdf, p. 6)", 1000, 50

    def weak(system, user):
        return "I don't know.", 900, 10

    results = run_comparison(questions, contexts, {"good": good, "weak": weak}, {"good": {"input": 1.0, "output": 2.0}})

    assert results["good"]["correct"] == 2 and results["good"]["cites_page"] == 2
    assert results["weak"]["correct"] == 0 and results["weak"]["cites_page"] == 0
    assert results["good"]["cost_per_answer"] == pytest.approx(0.0011)
    assert results["weak"]["cost_per_answer"] is None
    assert "context one" in seen[0] and "context two" in seen[1]

    report = format_report(results, 2, "hybrid")
    assert "| good | 2/2 (100%) | 2/2 |" in report
    assert "weak got wrong:" in report and "missing summit bridge" in report


def test_api_errors_count_as_wrong_instead_of_crashing(monkeypatch):
    monkeypatch.setattr("compare_llms.time.sleep", lambda s: None)

    def broken(system, user):
        raise RuntimeError("rate limited")

    q = [{"q": "Which company?", "pages": [["ai report.pdf", 2]], "facts": [["summit bridge"]]}]
    results = run_comparison(q, ["ctx"], {"broken": broken}, {})
    assert results["broken"]["correct"] == 0 and results["broken"]["errors"] == 1
    assert "RuntimeError: rate limited" in format_report(results, 1, "bm25")


# ---- the answer key itself ----

def test_every_question_has_an_answer_key():
    assert len(QUESTIONS) == 32
    for item in QUESTIONS:
        assert item["facts"] and all(group for group in item["facts"]), item["q"]


def test_every_answer_key_fact_appears_on_a_labeled_page():
    """Guards against a key that expects something the documents never say."""
    pypdf = pytest.importorskip("pypdf")
    pages = {}
    for name in ("ai-pdf.pdf", "ai report.pdf"):
        reader = pypdf.PdfReader(os.path.join(ROOT, "data", name))
        for i, page in enumerate(reader.pages):
            pages[(name, i)] = page.extract_text()
    for item in QUESTIONS:
        source = " ".join(pages[tuple(p)] for p in item["pages"])
        assert missing_facts(source, item["facts"]) == [], item["q"]


def test_non_answers_fail_the_key():
    """'I don't know' or just restating the question must never count as correct."""
    for item in QUESTIONS:
        assert missing_facts("I don't know.", item["facts"]), item["q"]
        assert missing_facts(item["q"], item["facts"]), item["q"]
