"""
Learning-to-rank reranker for ResearchFlow.

BM25 finds a correct page in its top 10 for every labeled question, but often not
at rank 1. This script trains a small model to reorder BM25's top 10 using simple
features, and measures it with leave-one-question-out cross-validation: every
question is scored by a model that never saw it during training.

Features for each (question, candidate chunk):
  bm25           raw BM25 score
  bm25_rel       BM25 score divided by the best score for that question
  bm25_rr        1 / BM25 rank
  coverage       share of the question's content words found in the chunk
  idf_coverage   the same, weighted by how rare each word is
  bigram         share of the question's word pairs found in the chunk
  length         log of the chunk length in words
  dense_rr       1 / rank in Gemini embedding search (only with --dense)

Run from the repo root:
  python eval/rerank.py            # BM25 features only, no API key needed
  python eval/rerank.py --dense    # adds embedding features (needs GOOGLE_API_KEY)
"""

import json
import math
import os
import re
import statistics
import sys

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K = 4
DEPTH = 10

STOPWORDS = set(
    "a an the of to in on for and or is are was were be been do does did can could should "
    "would what which who whom how why when where that this these those it its by with as at "
    "from into about than then there their they them i you we he she his her our your my me "
    "not no if so such any all some more most other".split()
)

FEATURES = ["bm25", "bm25_rel", "bm25_rr", "coverage", "idf_coverage", "bigram", "length"]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def content_words(text):
    return [t for t in tokenize(text) if t not in STOPWORDS]


class Corpus:
    """Chunk texts plus the BM25 index and word statistics the features need."""

    def __init__(self, texts):
        self.texts = texts
        self.tokens = [tokenize(t) for t in texts]
        self.token_sets = [set(t) for t in self.tokens]
        self.bigram_sets = [set(zip(t, t[1:])) for t in self.tokens]
        self.bm25 = BM25Okapi(self.tokens)
        n = len(texts)
        df = {}
        for s in self.token_sets:
            for w in s:
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}

    def bm25_top(self, question, depth=DEPTH):
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:depth]
        return order, scores


def features(corpus, question, candidates, scores, dense_ranking=None):
    """One feature row per candidate chunk, in the order given."""
    words = set(content_words(question))
    qtokens = content_words(question)
    bigrams = set(zip(qtokens, qtokens[1:]))
    best = max(scores[candidates[0]], 1e-9)
    idf_total = sum(corpus.idf.get(w, 0.0) for w in words) or 1.0
    dense_pos = {cid: p for p, cid in enumerate(dense_ranking or [])}
    rows = []
    for rank, cid in enumerate(candidates):
        found = words & corpus.token_sets[cid]
        row = [
            scores[cid],
            scores[cid] / best,
            1 / (rank + 1),
            len(found) / len(words) if words else 0.0,
            sum(corpus.idf.get(w, 0.0) for w in found) / idf_total,
            len(bigrams & corpus.bigram_sets[cid]) / len(bigrams) if bigrams else 0.0,
            math.log(1 + len(corpus.tokens[cid])),
        ]
        if dense_ranking is not None:
            row.append(1 / (dense_pos[cid] + 1) if cid in dense_pos else 0.0)
        rows.append(row)
    return rows


def build_dataset(corpus, questions, pages_of, dense_rankings=None):
    """Candidates, feature rows and 0/1 labels for every question."""
    data = []
    for qi, item in enumerate(questions):
        relevant = {tuple(p) for p in item["pages"]}
        candidates, scores = corpus.bm25_top(item["q"])
        dense = dense_rankings[qi] if dense_rankings is not None else None
        rows = features(corpus, item["q"], candidates, scores, dense)
        labels = [int(pages_of[c] in relevant) for c in candidates]
        data.append({"candidates": candidates, "X": rows, "y": labels})
    return data


def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))


def leave_one_out_rankings(data):
    """Rerank each question with a model trained on all the other questions."""
    rankings = []
    for held_out in range(len(data)):
        X = [row for i, d in enumerate(data) if i != held_out for row in d["X"]]
        y = [lab for i, d in enumerate(data) if i != held_out for lab in d["y"]]
        model = new_model().fit(np.array(X), np.array(y))
        probs = model.predict_proba(np.array(data[held_out]["X"]))[:, 1]
        order = sorted(range(len(probs)), key=lambda j: -probs[j])
        rankings.append([data[held_out]["candidates"][j] for j in order])
    return rankings


def score(rankings, questions, pages_of, k=K):
    """Recall@1, Recall@k and MRR, counting a hit when a chunk's page is labeled relevant."""
    hit1 = hitk = 0
    rr = []
    for ranking, item in zip(rankings, questions):
        relevant = {tuple(p) for p in item["pages"]}
        found = [pages_of[c] in relevant for c in ranking]
        hit1 += found[0]
        hitk += any(found[:k])
        rr.append(1 / (found.index(True) + 1) if True in found else 0.0)
    n = len(questions)
    return {"recall@1": hit1 / n, f"recall@{k}": hitk / n, "mrr": statistics.mean(rr)}


def feature_weights(data):
    """Standardized weights of a model trained on every question, for reading what it learned."""
    X = [row for d in data for row in d["X"]]
    y = [lab for d in data for lab in d["y"]]
    model = new_model().fit(np.array(X), np.array(y))
    return model[-1].coef_[0]


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from evaluate import load_chunks, page_of

    use_dense = "--dense" in sys.argv
    chunks = load_chunks()
    questions = json.load(open("eval/questions.json"))
    corpus = Corpus([c.page_content for c in chunks])
    pages_of = [page_of(c) for c in chunks]

    dense_rankings = None
    names = list(FEATURES)
    if use_dense:
        from evaluate import Dense

        dense = Dense(chunks)
        dense_rankings = [dense.rank(item["q"]) for item in questions]
        names.append("dense_rr")

    data = build_dataset(corpus, questions, pages_of, dense_rankings)
    baseline = score([d["candidates"] for d in data], questions, pages_of)
    reranked = score(leave_one_out_rankings(data), questions, pages_of)

    print(f"{len(questions)} questions, {len(chunks)} chunks, reranking BM25's top {DEPTH}")
    print("leave-one-question-out cross-validation\n")
    for name, s in (("bm25", baseline), ("reranked", reranked)):
        print(f"{name:9s} Recall@1 {s['recall@1']:6.1%}   Recall@{K} {s[f'recall@{K}']:6.1%}   MRR {s['mrr']:.3f}")
    print("\nfeature weights (standardized, trained on all questions):")
    for name, w in sorted(zip(names, feature_weights(data)), key=lambda p: -abs(p[1])):
        print(f"  {name:13s} {w:+.2f}")


if __name__ == "__main__":
    main()
