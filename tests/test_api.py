import io
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from api.library import MAX_UPLOAD_BYTES, safe_filename, UploadError
from api.main import create_app

ROOT = Path(__file__).resolve().parents[1]


def make_pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for text in pages:
        c.drawString(72, 720, text)
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def client(tmp_path):
    lib = tmp_path / "data"
    shutil.copytree(ROOT / "data", lib)
    with TestClient(create_app(str(lib), use_agent=False)) as c:
        c.lib_dir = lib
        yield c


def test_library_loads_the_shipped_pdfs(client):
    docs = client.get("/documents").json()["documents"]
    assert {d["file"] for d in docs} == {"ai report.pdf", "ai-pdf.pdf"}
    assert sum(d["chunks"] for d in docs) == 85
    assert client.get("/health").json()["mode"] == "passages"


def test_search_through_the_api_matches_the_retrieval_eval(client):
    """Same chunks and retriever as eval/evaluate.py, so Recall@4 must match it (31/32)."""
    questions = json.loads((ROOT / "eval/questions.json").read_text())
    hits = 0
    for item in questions:
        relevant = {(f, p + 1) for f, p in item["pages"]}
        results = client.post("/search", json={"query": item["q"], "k": 4}).json()["results"]
        hits += any((r["file"], r["page"]) in relevant for r in results)
    assert hits == 31


def test_upload_then_find_it_on_the_right_page(client):
    pdf = make_pdf(["Intro page about nothing.", "Zeolite catalysts lower reaction temperature by 40 kelvin."])
    r = client.post("/documents", files={"file": ("catalysts.pdf", pdf, "application/pdf")})
    assert r.status_code == 201 and r.json() == {"file": "catalysts.pdf", "pages": 2, "chunks": 2}
    top = client.post("/search", json={"query": "zeolite catalysts temperature"}).json()["results"][0]
    assert (top["file"], top["page"]) == ("catalysts.pdf", 2)


def test_ask_without_an_llm_returns_cited_passages_and_keeps_the_thread(client):
    r = client.post("/ask", json={"question": "Which Gemini model is meant for cheap, high-volume subagent work?"}).json()
    assert r["mode"] == "passages" and r["citations"]
    assert r["citations"][0]["file"] == "ai-pdf.pdf" and r["citations"][0]["page"] == 1
    again = client.post("/ask", json={"question": "And what about latency?", "thread_id": r["thread_id"]}).json()
    assert again["thread_id"] == r["thread_id"]


@pytest.mark.parametrize("name, body, status", [
    ("notes.txt", make_pdf(["hi"]), 415),               # wrong extension
    ("fake.pdf", b"MZ\x90\x00 not a pdf", 415),         # PDF name, not PDF bytes
    ("broken.pdf", b"%PDF-1.4 garbage", 422),            # PDF header, unreadable
    ("blank.pdf", make_pdf([""]), 422),                  # no extractable text
    ("ai-pdf.pdf", make_pdf(["dup"]), 409),              # already in the library
])
def test_bad_uploads_are_rejected(client, name, body, status):
    assert client.post("/documents", files={"file": (name, body, "application/pdf")}).status_code == status


def test_oversized_upload_is_rejected(client):
    big = b"%PDF-1.4" + b"0" * MAX_UPLOAD_BYTES
    assert client.post("/documents", files={"file": ("big.pdf", big, "application/pdf")}).status_code == 413


def test_path_traversal_names_stay_inside_the_library(client):
    r = client.post("/documents", files={"file": ("../../outside.pdf", make_pdf(["Traversal test text."]), "application/pdf")})
    assert r.status_code == 201 and r.json()["file"] == "outside.pdf"
    assert (client.lib_dir / "outside.pdf").exists()
    assert not (client.lib_dir.parent / "outside.pdf").exists()


@pytest.mark.parametrize("raw, safe", [
    ("report.pdf", "report.pdf"),
    ("..\\..\\win.pdf", "win.pdf"),
    ("we$ird<name>.pdf", "we_ird_name_.pdf"),
])
def test_safe_filename(raw, safe):
    assert safe_filename(raw) == safe


def test_safe_filename_rejects_non_pdf():
    with pytest.raises(UploadError):
        safe_filename("payload.exe")


@pytest.mark.parametrize("path, body", [
    ("/search", {"query": "x"}),
    ("/search", {"query": "agents", "k": 99}),
    ("/ask", {"question": "hi"}),
    ("/ask", {"question": "What is RAG?", "thread_id": "bad id with spaces"}),
])
def test_bad_input_is_422(client, path, body):
    assert client.post(path, json=body).status_code == 422


def test_ask_drops_weak_matches_but_keeps_every_relevant_passage(client):
    pdf = make_pdf(["Intro page.", "Zeolite catalysts lower reaction temperature by 40 kelvin."])
    client.post("/documents", files={"file": ("catalysts.pdf", pdf, "application/pdf")})
    r = client.post("/ask", json={"question": "How much do zeolite catalysts lower reaction temperature?"}).json()
    assert [(c["file"], c["page"]) for c in r["citations"]] == [("catalysts.pdf", 2)]
    # the cutoff must not cost recall on the labeled questions: still 31 of 32 cite a correct page
    questions = json.loads((ROOT / "eval/questions.json").read_text())
    hits = 0
    for item in questions:
        relevant = {(f, p + 1) for f, p in item["pages"]}
        cites = client.post("/ask", json={"question": item["q"]}).json()["citations"]
        hits += any((c["file"], c["page"]) in relevant for c in cites)
    assert hits == 31
