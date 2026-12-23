# ResearchFlow

ResearchFlow is an AI-powered research assistant that uses Retrieval-Augmented Generation (RAG) and agentic workflows to answer questions grounded in uploaded research documents.

Instead of relying only on an LLM's existing knowledge, ResearchFlow retrieves relevant information from local PDFs and provides that context to an AI agent, allowing it to generate responses grounded in the source material.

## Features

- Ingest and process research PDFs
- Split documents into retrieval-friendly chunks
- Generate semantic embeddings using Google Gemini
- Store and retrieve document embeddings with Chroma
- Search documents using semantic similarity
- Expose document retrieval as a LangChain tool
- Allow an AI agent to decide when document retrieval is necessary
- Maintain short-term conversational state using LangGraph memory
- Preserve source and page metadata for grounded responses
- Serve it all through a FastAPI back end and a React + TypeScript web app

## Web app and API

![ResearchFlow UI](docs/researchflow-ui.png)

ResearchFlow now runs as a web app. A FastAPI back end (`api/`) sits in front of the document library, and a React + TypeScript front end (`web/`) uses TanStack Query.

| Endpoint | What it does |
|---|---|
| `GET /documents` | PDFs in the library, with page and chunk counts |
| `POST /documents` | upload a PDF; it is checked, chunked and indexed right away |
| `POST /search` | BM25 search; returns passages with file and page |
| `POST /ask` | a question in a thread; answered by the LangGraph agent with memory when `GOOGLE_API_KEY` is set, otherwise by the best cited passages |

**Search uses BM25**, the retriever the eval picked. The API uses the same 1,000-character chunks as the eval, so it serves exactly what was measured. A test checks that the API still gets **31 of 32** labeled questions right (96.9% Recall@4). BM25 also needs no API key, so search works offline.

**Answers drop weak matches.** On the 32 labeled questions, every relevant passage scored at least 42% of the top score, so `/ask` keeps only passages at or above 35% of it. A test checks that this removes noise (a one-page upload now gets one citation instead of three unrelated ones) and still cites a correct page for 31 of 32 questions.

**Upload safety:**
- Only real PDFs are accepted: the `.pdf` name and the `%PDF-` header are both checked.
- Files are capped at 20 MB, and a PDF with no extractable text is rejected.
- File names are stripped to their base name and safe characters, so `../../x.pdf` can't be written outside the library.
- Duplicates get a 409.
- Keys live in `.env` (see `.env.example`) and never in code.

**Speed:** `scripts/loadtest.py` sent 1,000 search requests (the 32 eval questions, cycled) from 8 concurrent clients against uvicorn. Over 3 runs, p50 was **5.8–6.4 ms** and p95 **8.4–10.4 ms**, at about 1,150–1,320 requests a second, with every request returning 200. Those are local numbers for this 85-chunk library.

**Tests:** 20 API tests plus 6 Vitest tests. They cover:
- search matching the eval
- uploading and then finding a passage on the right page
- bad uploads (wrong type, fake PDF, unreadable, no text, duplicate, oversized)
- path traversal
- input limits
- thread IDs

I broke the upload and search code 7 ways on purpose (no path stripping, no PDF check, no size cap, overwriting allowed, text-less PDFs accepted, 0-based pages, no `k` limit). The tests catch all 7. I also checked the UI end to end in headless Chrome: list, reject a `.txt`, upload a PDF, and ask two questions with cited pages. There were no console errors.

```bash
pip install -r requirements.txt
uvicorn api.main:app --port 8001
cd web && npm install && VITE_API_URL=http://localhost:8001 npm run dev
```

## Tech Stack

- Python
- LangChain
- LangGraph
- Google Gemini
- Google Generative AI Embeddings
- Chroma
- PyPDFLoader
- RecursiveCharacterTextSplitter

## Architecture

ResearchFlow follows a RAG-based pipeline:

```text
Research PDFs
      |
      v
Document Loader
      |
      v
Text Chunking
      |
      v
Gemini Embeddings
      |
      v
Chroma Vector Database
      |
      v
Semantic Retriever
      |
      v
rag_search Tool
      |
      v
LangChain / LangGraph Agent
      |
      v
Grounded Research Response
```

## Document Ingestion

Research documents are loaded from a directory using `DirectoryLoader` and `PyPDFLoader`.

The documents are then divided into smaller chunks using `RecursiveCharacterTextSplitter`.

Example configuration:

```python
chunk_size = 1000
chunk_overlap = 200
```

Chunking allows the retrieval system to locate specific sections of a document rather than passing entire PDFs to the model.

## Embeddings and Vector Search

Document chunks are converted into vector embeddings using Google's embedding model through:

```python
GoogleGenerativeAIEmbeddings
```

The vectors are stored in a persistent Chroma vector database.

The vector store is exposed as a retriever configured to return the most relevant document chunks:

```python
retriever = vector_store.as_retriever(
    search_kwargs={"k": 4}
)
```

## RAG Search Tool

ResearchFlow exposes the retrieval system to the AI agent through a custom LangChain tool:

```python
@tool("rag_search")
```

The tool searches uploaded research documents and returns information including:

- Page content
- Source document
- Page number

The agent can invoke this tool when a question may be answered using the uploaded research material.

This allows retrieval to become part of the agent's reasoning workflow instead of being executed unconditionally for every question.

## Agent Memory

ResearchFlow uses LangGraph short-term memory with `InMemorySaver`.

This allows the agent to maintain conversational state within a thread and use previous messages as context during follow-up questions.

## Example

Example research question:

```text
What is agent misalignment?
```

ResearchFlow searches the uploaded documents for relevant passages and uses the retrieved context to construct a grounded response.

An example response may reference information such as:

```text
(ai report.pdf, p. 0)
(ai report.pdf, p. 1)
```

This makes it easier to trace generated research answers back to the underlying documents.

## Project Structure

A typical project structure looks like:

```text
researchflow/
│
├── main.py
│
├── rag/
│   ├── loader.py
│   ├── vectorstore.py
│   └── ...
│
├── tools/
│   ├── rag_tool.py
│   └── ...
│
├── documents/
│   └── research PDFs
│
├── chroma_db/
│
├── requirements.txt
└── README.md
```

The exact structure may vary as the project evolves.

## Setup

Clone the repository:

```bash
git clone <your-repository-url>
cd researchflow
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file and add the required API credentials:

```env
GOOGLE_API_KEY=your_google_api_key
```

Do not commit the `.env` file or API keys to GitHub.

## Run

After adding research documents and configuring the environment:

```bash
python3 main.py
```

Enter a research question when prompted.

## What I Learned

Building ResearchFlow helped me understand how modern AI applications combine LLMs with external knowledge systems.

In particular, I gained hands-on experience with:

- Retrieval-Augmented Generation
- Semantic search
- Vector databases
- Embedding models
- Document chunking
- LLM tool calling
- Agent workflows
- Conversational state
- Grounding AI responses in private documents

The project also demonstrated the difference between directly prompting an LLM and building an agent capable of retrieving external information when needed.

## Retrieval Evaluation

Write-up of the results and what they taught me: [Choosing a retriever for ResearchFlow](docs/choosing-retrieval.md).

`eval/evaluate.py` measures how often retrieval finds the page that actually answers a question.
`eval/questions.json` holds 32 hand-written questions, each labeled with the PDF page(s) that answer it
and worded differently from the source text. It compares three retrievers over the same
1,000-character chunks the app uses:

- **bm25**: keyword search
- **dense**: Gemini embeddings stored in Chroma
- **hybrid**: both, merged with reciprocal rank fusion

and reports Recall@1, Recall@4, MRR, and median retrieval time, plus every question each retriever missed.

```bash
python eval/evaluate.py          # all three (needs GOOGLE_API_KEY in .env)
python eval/evaluate.py --bm25   # keyword baseline only, no API key
python eval/evaluate.py --bm25 --elastic   # adds Elasticsearch (English analyzer); needs ELASTICSEARCH_URL
```

GitHub Actions starts an Elasticsearch 8 server and runs the keyword and Elasticsearch comparison on every push.

## Learning-to-Rank Reranker

`eval/rerank.py` trains a logistic-regression reranker over BM25's top 10 using 7 features (BM25 score,
relative score and rank, content-word and rare-word coverage, word-pair overlap, and chunk length),
plus the Gemini embedding rank with `--dense`. It is scored with leave-one-question-out cross-validation,
so every question is ranked by a model that never saw it.

Result with keyword features only:

| Method | Recall@1 | Recall@4 | MRR |
|---|---|---|---|
| BM25 | 81.2% | 96.9% | 0.880 |
| Reranker (cross-validated) | 81.2% | 96.9% | 0.885 |

The reranker matches BM25 almost exactly: features built from word overlap carry the same signal BM25
already uses. The features were not tuned against this result, since with 32 questions that would
only fit the test set. A real gain needs semantic signal, which `--dense` adds.

```bash
python eval/rerank.py            # keyword features, no API key
python eval/rerank.py --dense    # adds embedding rank (needs GOOGLE_API_KEY)
```


## LLM Comparison

`eval/compare_llms.py` answers the same 32 questions with each model and scores the answers, so choosing
a model is a measured decision instead of a guess. Every model receives the exact same top-4 retrieved
passages for a question, so the only thing that changes between runs is the model.

Each question in `eval/questions.json` has an answer key (`facts`) written from the labeled pages. An answer
counts as correct only if it contains every fact. For each model the script reports:

- **Correct**: answers containing every fact in the key
- **Cites right page**: answers citing at least one page labeled as answering the question
- **Median latency**: seconds per answer
- **Cost per answer**: from token usage and `eval/prices.json` (update the prices there when they change)

and lists every question each model got wrong, with the fact it left out.

```bash
python eval/compare_llms.py                       # Gemini 2.5 Flash vs GPT-5 mini (needs GOOGLE_API_KEY and OPENAI_API_KEY)
python eval/compare_llms.py --models google_genai:gemini-2.5-flash openai:gpt-5-mini --out eval/llm_comparison.md
python eval/compare_llms.py --retriever bm25      # fix retrieval to keyword search
```

Latest run (Dec 23, 2026, BM25 retrieval, full output in `eval/llm_comparison.md`):

| Model | Correct | Cites right page | Median latency | Cost per answer |
|---|---|---|---|---|
| Gemini 2.5 Flash | 29/32 (91%) | 29/32 | 0.93 s | $0.00040 |
| Gemini 3.5 Flash-Lite | 29/32 (91%) | 30/32 | 1.02 s | $0.00041 |

The two models missed the same 3 questions, so those misses point at the retrieved passages or the answer key,
not at the model. Flash-Lite is the "smaller" model but costs the same per token today, so it gives no savings here.
(Gemini 2.5 Flash-Lite is no longer offered to new API keys, so 3.5 Flash-Lite stands in for it.)

The scoring rules are covered by offline tests that run in GitHub Actions on every push (`pytest tests`),
including checks that every fact in the answer key actually appears on its labeled page and that
non-answers like "I don't know" never count as correct.
