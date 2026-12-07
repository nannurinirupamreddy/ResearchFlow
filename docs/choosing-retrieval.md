# Choosing a retriever for ResearchFlow: what 32 questions told me

ResearchFlow answers questions from a folder of PDFs and cites the page it used. If retrieval hands the model the wrong page, nothing after it can fix the answer, so before changing anything I wanted to know how good retrieval actually was. This is what I measured, what surprised me, and what I'd do next.

## The test set

I wrote 32 questions about the two PDFs in `data/` and labeled each one with the page that answers it. I worded every question differently from the source on purpose. If a question copies the sentence it's about, keyword search looks perfect and the test proves nothing.

Each retriever searches the same 85 chunks the app uses (1,000 characters, 200 overlap). I score three things:

- **Recall@1**: is the right page the first result?
- **Recall@4**: is it anywhere in the top 4? The app gives the model 4 chunks, so this is the number that decides whether the model can answer at all.
- **MRR**: mean reciprocal rank. 1.0 means the right page is always first; 0.5 means it's usually second.

## Results

| Retriever | Recall@1 | Recall@4 | MRR | Time per query |
|---|---|---|---|---|
| BM25 (`rank_bm25`, plain tokens) | 78.1% | 96.9% | 0.865 | 0.2 ms |
| BM25 + learning-to-rank reranker | 78.1% | 96.9% | 0.870 | |
| Elasticsearch 8, English analyzer | 81.2% | 96.9% | 0.889 | 6.4 ms |

All three run in GitHub Actions on every push, against a real Elasticsearch server.

Dense (Gemini embeddings) and hybrid retrieval need an API key, so they run locally with `python eval/evaluate.py` instead of in CI.

## What I learned

**Plain keyword search was already strong.** BM25 found the right page in its top 4 for 31 of 32 questions. The one miss was "What happened in the control condition with no threats and no goal conflict?" The answer page describes it in different words, so word matching had nothing to grab. That's the kind of question embeddings exist for.

**Stemming beat a trained model.** Elasticsearch's English analyzer reduces words to their stems ("threatened" and "threats" both match "threat"). That one change raised MRR from 0.865 to 0.889 and put the right page first one more time, without any training. It costs about 6 ms per query instead of 0.2 ms and needs a server to run, which is fine for a research tool but worth knowing.

**The reranker taught me more by failing.** I trained a logistic-regression reranker on 7 features over BM25's top 10 (BM25 score, relative rank, word coverage, rare-word coverage, word-pair overlap, chunk length) and scored it with leave-one-question-out cross-validation, so no question was ranked by a model that had seen it. It moved MRR from 0.865 to 0.870, which is noise. Every feature I gave it was built from word overlap, which is the same signal BM25 already uses. A reranker can only improve on what it can see.

I also didn't tune the features after seeing that result. With 32 questions, tweaking until the number goes up would just fit the test set and report a gain that isn't real.

## What I'd do next

1. **Add a semantic signal to the reranker.** The `--dense` flag adds the embedding rank as a feature. That's the information BM25 is missing on questions like the control-condition one.
2. **Write more questions.** 32 is enough to compare retrievers and catch regressions, but one question is about 3 points of Recall@1, so small differences aren't meaningful.
3. **Keep it in CI.** BM25, the reranker, and Elasticsearch already run on every push, so a change to chunking or tokenizing that hurts retrieval shows up before it reaches the app.

## Reproduce it

```bash
python eval/evaluate.py --bm25             # BM25 only, no API key
python eval/evaluate.py --bm25 --elastic   # adds Elasticsearch (needs ELASTICSEARCH_URL)
python eval/rerank.py                      # reranker, cross-validated
python eval/evaluate.py                    # adds dense and hybrid (needs GOOGLE_API_KEY)
```
