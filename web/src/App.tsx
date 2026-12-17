import { useRef, useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, citeLabel, snippet, uploadProblem, type AskResponse } from "./api";

interface Turn { question: string; response: AskResponse }

export default function App() {
  const qc = useQueryClient();
  const docs = useQuery({ queryKey: ["documents"], queryFn: api.documents });
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const upload = useMutation({
    mutationFn: api.upload,
    onSuccess: () => { setUploadError(null); qc.invalidateQueries({ queryKey: ["documents"] }); },
    onError: (e: Error) => setUploadError(e.message),
  });

  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const threadId = turns.at(-1)?.response.thread_id;
  const ask = useMutation({
    mutationFn: (q: string) => api.ask(q, threadId),
    onSuccess: (response, q) => { setTurns((t) => [...t, { question: q, response }]); setQuestion(""); },
  });

  function onFile(file: File | undefined) {
    if (!file) return;
    const problem = uploadProblem(file);
    if (problem) { setUploadError(problem); return; }
    upload.mutate(file);
    if (fileInput.current) fileInput.current.value = "";
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    if (question.trim().length >= 3) ask.mutate(question.trim());
  }

  return (
    <main>
      <aside>
        <h2>Library</h2>
        {docs.isLoading && <p>Loading…</p>}
        <ul className="docs">
          {docs.data?.map((d) => <li key={d.file}><strong>{d.file}</strong><span>{d.pages} pages · {d.chunks} chunks</span></li>)}
        </ul>
        <label className="upload">
          Add a PDF
          <input ref={fileInput} type="file" accept="application/pdf,.pdf" onChange={(e) => onFile(e.target.files?.[0])} />
        </label>
        {upload.isPending && <p aria-live="polite">Indexing…</p>}
        {uploadError && <p role="alert" className="error">{uploadError}</p>}
      </aside>

      <section className="chat">
        <h1>ResearchFlow</h1>
        {turns.length === 0 && <p className="hint">Ask a question about your documents. Answers cite the file and page.</p>}
        {turns.map((t, i) => (
          <article key={i} className="turn">
            <p className="q">{t.question}</p>
            <p className="a">{t.response.answer}</p>
            {t.response.citations.length > 0 && (
              <ol className="cites">
                {t.response.citations.map((c, j) => (
                  <li key={j}><span className="cite">{citeLabel(c)}</span> {snippet(c.text)}</li>
                ))}
              </ol>
            )}
          </article>
        ))}
        {ask.error && <p role="alert" className="error">{ask.error.message}</p>}
        <form onSubmit={submit}>
          <input aria-label="Question" placeholder="e.g. Which Gemini model is meant for cheap subagent work?" value={question}
                 onChange={(e) => setQuestion(e.target.value)} />
          <button disabled={ask.isPending || question.trim().length < 3}>{ask.isPending ? "Searching…" : "Ask"}</button>
        </form>
        {threadId && <button className="link" onClick={() => setTurns([])}>New thread</button>}
      </section>
    </main>
  );
}
