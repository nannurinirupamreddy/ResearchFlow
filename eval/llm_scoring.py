"""
Scoring helpers for the LLM comparison (eval/compare_llms.py).

Kept free of LangChain and API clients so the rules can be unit-tested offline.

Answer key format (the "facts" field in eval/questions.json):
  facts = [group, group, ...]   every group must be present for the answer to count as correct
  group = [phrase, phrase, ...] any one phrase in the group is enough
  A phrase ending in "*" matches as a word prefix ("generaliz*" matches "generalizes").
Matching is case-insensitive and treats hyphens and dashes as spaces, so
"Flash-Lite" matches "flash lite" and "1,000" matches "1000". Ligatures in PDF
text ("ﬂ") are unfolded first.
"""

import re
import unicodedata

CITATION = re.compile(r"\(([^()]+?\.pdf),\s*p\.?\s*(\d+)\)", re.IGNORECASE)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[‐-―−-]", " ", text)
    text = text.replace("’", "'")
    text = re.sub(r"(\d),(\d)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def _phrase_pattern(phrase):
    prefix = phrase.endswith("*")
    body = re.escape(normalize(phrase.rstrip("*")))
    end = "" if prefix else r"(?![a-z0-9])"
    return re.compile(r"(?<![a-z0-9])" + body + end)


def phrase_in(phrase, normalized_text):
    return _phrase_pattern(phrase).search(normalized_text) is not None


def missing_facts(answer, facts):
    """Return the fact groups the answer does not mention (empty list = correct)."""
    text = normalize(answer)
    return [group for group in facts if not any(phrase_in(p, text) for p in group)]


def cited_pages(answer):
    """Pages cited as (file.pdf, p. N), returned as a set of (file, page) tuples."""
    return {(name.strip(), int(page)) for name, page in CITATION.findall(answer)}


def cites_correct_page(answer, pages):
    return bool(cited_pages(answer) & {tuple(p) for p in pages})


def cost_usd(input_tokens, output_tokens, price):
    """price = {"input": $ per 1M tokens, "output": $ per 1M tokens}; None if unknown."""
    if not price:
        return None
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000
