import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))

from rerank import FEATURES, Corpus, build_dataset, features, leave_one_out_rankings, score  # noqa: E402

TEXTS = [
    "gemini flash lite is a cheap model for high volume subagent work",
    "structured outputs make gemini reply in json for automated processing",
    "the transcribe model gives speaker diarization and word timestamps",
    "claude blackmailed an executive to avoid being shut down at 5 pm",
    "sixteen leading models were stress tested for risky agent behavior",
    "the control condition had no threats and no goal conflict",
]
PAGES = [("doc.pdf", i) for i in range(len(TEXTS))]


def test_one_feature_row_per_candidate_with_expected_columns():
    corpus = Corpus(TEXTS)
    candidates, scores = corpus.bm25_top("which model gives word timestamps")
    rows = features(corpus, "which model gives word timestamps", candidates, scores)
    assert len(rows) == len(candidates)
    assert all(len(r) == len(FEATURES) for r in rows)
    top = rows[0]
    assert top[1] == pytest.approx(1.0)  # best candidate's score relative to the best is 1
    assert top[2] == pytest.approx(1.0)  # reciprocal rank of rank 1


def test_coverage_counts_content_words_not_stopwords():
    corpus = Corpus(TEXTS)
    question = "what is the transcribe model"
    candidates, scores = corpus.bm25_top(question)
    rows = dict(zip(candidates, features(corpus, question, candidates, scores)))
    # "transcribe" and "model" both appear in chunk 2; "what is the" are ignored.
    assert rows[2][FEATURES.index("coverage")] == pytest.approx(1.0)


def test_dense_rank_adds_one_column():
    corpus = Corpus(TEXTS)
    candidates, scores = corpus.bm25_top("json output")
    rows = features(corpus, "json output", candidates, scores, dense_ranking=[1, 0])
    assert all(len(r) == len(FEATURES) + 1 for r in rows)
    by_id = dict(zip(candidates, rows))
    assert by_id[1][-1] == pytest.approx(1.0)
    assert by_id[0][-1] == pytest.approx(0.5)


def test_labels_mark_candidates_on_relevant_pages():
    corpus = Corpus(TEXTS)
    questions = [{"q": "speaker diarization timestamps", "pages": [["doc.pdf", 2]]}]
    data = build_dataset(corpus, questions, PAGES)
    labels = dict(zip(data[0]["candidates"], data[0]["y"]))
    assert labels[2] == 1
    assert sum(data[0]["y"]) == 1


def test_score_matches_hand_computed_metrics():
    questions = [{"q": "a", "pages": [["doc.pdf", 0]]}, {"q": "b", "pages": [["doc.pdf", 1]]}]
    rankings = [[0, 1, 2], [2, 3, 4, 5, 1]]  # first question hit at rank 1, second at rank 5
    result = score(rankings, questions, PAGES, k=4)
    assert result["recall@1"] == pytest.approx(0.5)
    assert result["recall@4"] == pytest.approx(0.5)
    assert result["mrr"] == pytest.approx((1 + 1 / 5) / 2)


def test_held_out_question_is_reranked_by_what_the_others_teach():
    """If one feature perfectly marks relevant candidates in the training questions, the
    model must learn it and move the held-out question's relevant candidate to rank 1."""
    data = []
    for q in range(6):
        candidates = list(range(q * 5, q * 5 + 5))
        relevant_at = 4  # BM25 put the right answer last every time
        X = [[float(j == relevant_at), 1 / (j + 1)] for j in range(5)]
        y = [int(j == relevant_at) for j in range(5)]
        data.append({"candidates": candidates, "X": X, "y": y})
    rankings = leave_one_out_rankings(data)
    assert all(r[0] == d["candidates"][4] for r, d in zip(rankings, data))
