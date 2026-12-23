"""
Compare LLMs on ResearchFlow's 32 labeled questions.

Every model gets the exact same retrieved passages for each question, so the only
thing that changes between runs is the model. For each model it reports:
  correct          answer contains every fact in the answer key (eval/questions.json "facts")
  cites right page answer cites at least one page labeled as answering the question
  median latency   seconds per answer
  cost per answer  from token usage and eval/prices.json (edit prices there when they change)

Run from the repo root (needs GOOGLE_API_KEY, plus OPENAI_API_KEY for OpenAI models, in .env):
  python eval/compare_llms.py
  python eval/compare_llms.py --models google_genai:gemini-2.5-flash openai:gpt-5-mini
  python eval/compare_llms.py --retriever bm25 --out eval/llm_comparison.md
"""

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_scoring import cites_correct_page, cost_usd, missing_facts  # noqa: E402

K = 4
DEFAULT_MODELS = ["google_genai:gemini-2.5-flash", "openai:gpt-5-mini"]

SYSTEM_PROMPT = (
    "You are ResearchFlow, a research assistant. Answer the question using only the "
    "passages provided. Keep the answer to 1-3 sentences. Cite every page you use in the "
    "form (file.pdf, p. N), copying the file name and page number from the passage header. "
    "If the passages do not contain the answer, say you don't know."
)


def build_context(chunks):
    blocks = []
    for c in chunks:
        name = os.path.basename(c.metadata["source"])
        blocks.append(f"[{name}, p. {c.metadata['page']}]\n{c.page_content}")
    return "\n\n".join(blocks)


def user_message(question, context):
    return f"Passages:\n\n{context}\n\nQuestion: {question}"


def ask_with_retry(call, system, user, attempts=3):
    for attempt in range(attempts):
        try:
            return call(system, user)
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt * 5)


def run_comparison(questions, contexts, models, prices, pause=0.0):
    """models: {name: call(system, user) -> (text, input_tokens, output_tokens)}"""
    results = {}
    for name, call in models.items():
        rows = []
        for n, (item, context) in enumerate(zip(questions, contexts), 1):
            if pause and n > 1:
                time.sleep(pause)  # pacing for free-tier rate limits, outside the timed section
            start = time.perf_counter()
            try:
                text, tokens_in, tokens_out = ask_with_retry(call, SYSTEM_PROMPT, user_message(item["q"], context))
                error = None
            except Exception as exc:
                text, tokens_in, tokens_out, error = "", 0, 0, f"{type(exc).__name__}: {exc}"
            seconds = time.perf_counter() - start
            missing = missing_facts(text, item["facts"])
            mark = "error" if error else ("ok" if not missing else "missed a fact")
            print(f"  {name} {n}/{len(questions)}  {seconds:5.1f} s  {mark}", file=sys.stderr, flush=True)
            rows.append({
                "q": item["q"],
                "answer": text,
                "correct": not missing and error is None,
                "missing": missing,
                "cites_page": cites_correct_page(text, item["pages"]),
                "seconds": seconds,
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "error": error,
            })
        price = prices.get(name.split(":", 1)[-1])
        costs = [cost_usd(r["input_tokens"], r["output_tokens"], price) for r in rows]
        results[name] = {
            "rows": rows,
            "correct": sum(r["correct"] for r in rows),
            "cites_page": sum(r["cites_page"] for r in rows),
            "median_seconds": statistics.median(r["seconds"] for r in rows),
            "cost_per_answer": None if price is None else sum(costs) / len(rows),
            "errors": sum(r["error"] is not None for r in rows),
        }
    return results


def format_report(results, n, retriever):
    lines = [
        f"LLM comparison on {n} labeled questions (same top-{K} {retriever} passages for every model)",
        "",
        "| Model | Correct | Cites right page | Median latency | Cost per answer |",
        "|---|---|---|---|---|",
    ]
    for name, r in results.items():
        cost = "n/a (add to eval/prices.json)" if r["cost_per_answer"] is None else f"${r['cost_per_answer']:.5f}"
        lines.append(
            f"| {name} | {r['correct']}/{n} ({r['correct'] / n:.0%}) | {r['cites_page']}/{n} "
            f"| {r['median_seconds']:.2f} s | {cost} |"
        )
    for name, r in results.items():
        wrong = [row for row in r["rows"] if not row["correct"]]
        if wrong:
            lines += ["", f"{name} got wrong:"]
            for row in wrong:
                why = row["error"] or "missing " + "; ".join(" / ".join(g) for g in row["missing"])
                lines.append(f"- {row['q']} ({why})")
    return "\n".join(lines)


def langchain_model(spec):
    from langchain.chat_models import init_chat_model

    llm = init_chat_model(spec)

    def call(system, user):
        reply = llm.invoke([("system", system), ("user", user)])
        text = reply.text if isinstance(reply.text, str) else str(reply.text)
        usage = reply.usage_metadata or {}
        return text, usage.get("input_tokens", 0), usage.get("output_tokens", 0)

    return call


def retrieve_contexts(questions, retriever_name):
    from evaluate import BM25, Dense, Hybrid, load_chunks

    chunks = load_chunks()
    bm25 = BM25(chunks)
    if retriever_name == "bm25":
        retriever = bm25
    else:
        dense = Dense(chunks)
        retriever = dense if retriever_name == "dense" else Hybrid(bm25, dense)
    return [build_context([chunks[i] for i in retriever.rank(item["q"])[:K]]) for item in questions]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--out", help="also write the report (markdown) and raw answers (.json) here")
    parser.add_argument("--pause", type=float, default=0.0,
                        help="seconds to wait between calls (e.g. 7 for Gemini's free tier); not counted in latency")
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv()
    questions = json.load(open("eval/questions.json"))
    prices = json.load(open("eval/prices.json"))
    contexts = retrieve_contexts(questions, args.retriever)
    results = run_comparison(questions, contexts, {m: langchain_model(m) for m in args.models}, prices, args.pause)
    report = format_report(results, len(questions), args.retriever)
    print(report)
    if args.out:
        with open(args.out, "w") as f:
            f.write(report + "\n")
        with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
