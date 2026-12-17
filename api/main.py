"""ResearchFlow HTTP API (FastAPI + Pydantic v2).

  GET  /health
  GET  /documents              PDFs in the library with page and chunk counts
  POST /documents              upload a PDF (checked: type, size, name, readable text)
  POST /search                 BM25 search; returns passages with file and page
  POST /ask                    question in a thread: the LangGraph agent with memory
                               when GOOGLE_API_KEY is set, otherwise the best passages

Run:  uvicorn api.main:app --reload
"""
from __future__ import annotations

import os
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .library import MAX_UPLOAD_BYTES, Library, UploadError

load_dotenv()

RELATIVE_CUTOFF = 0.35


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    k: int = Field(4, ge=1, le=20)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    thread_id: str | None = Field(None, pattern=r"^[A-Za-z0-9-]{8,64}$")


class Citation(BaseModel):
    file: str
    page: int
    text: str


class AskResponse(BaseModel):
    thread_id: str
    mode: str  # "agent" (LLM) or "passages" (no LLM key configured)
    answer: str
    citations: list[Citation]


def create_app(library_dir: str = "./data", use_agent: bool | None = None) -> FastAPI:
    app = FastAPI(title="ResearchFlow")
    app.add_middleware(CORSMiddleware,
                       allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(","),
                       allow_methods=["GET", "POST"], allow_headers=["*"])
    lib = Library(library_dir)
    app.state.library = lib
    agent_on = use_agent if use_agent is not None else bool(os.environ.get("GOOGLE_API_KEY"))

    @app.get("/health")
    def health():
        return {"ok": True, "documents": len(lib.pages), "chunks": len(lib.chunks), "mode": "agent" if agent_on else "passages"}

    @app.get("/documents")
    def documents():
        return {"documents": lib.documents()}

    @app.post("/documents", status_code=201)
    async def upload(file: UploadFile):
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        try:
            return lib.add(file.filename or "", data)
        except UploadError as e:
            raise HTTPException(e.status, str(e))

    @app.post("/search")
    def search(req: SearchRequest):
        return {"results": lib.search(req.query, req.k)}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest):
        thread = req.thread_id or str(uuid.uuid4())
        passages = lib.search(req.question, 4)
        # drop weak keyword matches: on the 32 labeled eval questions every relevant passage
        # scored at least 42% of the top score, so 35% removes noise without losing evidence
        if passages:
            top = passages[0]["score"]
            passages = [p for p in passages if p["score"] >= RELATIVE_CUTOFF * top]
        cites = [Citation(file=p["file"], page=p["page"], text=p["text"][:400]) for p in passages]
        if not agent_on:
            answer = ("No LLM key is configured, so here are the passages that best match your question."
                      if passages else "Nothing in the library matches this question.")
            return AskResponse(thread_id=thread, mode="passages", answer=answer, citations=cites)
        from agent import agent  # imported lazily: needs the Gemini key and the Chroma index

        result = agent.invoke({"messages": [{"role": "user", "content": req.question}]},
                              config={"configurable": {"thread_id": thread}})
        return AskResponse(thread_id=thread, mode="agent", answer=result["messages"][-1].content, citations=cites)

    return app


app = create_app(os.environ.get("RESEARCHFLOW_DATA", "./data"))
