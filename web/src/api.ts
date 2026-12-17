// Typed client for the ResearchFlow API. VITE_API_URL defaults to the local server.
export const API_URL: string = import.meta.env.VITE_API_URL ?? "http://localhost:8001";

export interface Doc { file: string; pages: number; chunks: number }
export interface Citation { file: string; page: number; text: string }
export interface AskResponse { thread_id: string; mode: "agent" | "passages"; answer: string; citations: Citation[] }

export const MAX_UPLOAD_MB = 20;

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  documents: () => call<{ documents: Doc[] }>("/documents").then((r) => r.documents),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return call<Doc>("/documents", { method: "POST", body: form });
  },
  ask: (question: string, thread_id?: string) =>
    call<AskResponse>("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(thread_id ? { question, thread_id } : { question }),
    }),
};

/** Checks the browser can do before uploading; the server checks again. */
export function uploadProblem(file: { name: string; size: number }): string | null {
  if (!file.name.toLowerCase().endsWith(".pdf")) return "Only PDF files can be added.";
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return `PDFs must be under ${MAX_UPLOAD_MB} MB.`;
  if (file.size === 0) return "That file is empty.";
  return null;
}

/** "ai report.pdf", 3 -> "ai report.pdf, p. 3" */
export function citeLabel(c: { file: string; page: number }): string {
  return `${c.file}, p. ${c.page}`;
}

/** Trims a passage to about n characters at a word boundary. */
export function snippet(text: string, n = 220): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (clean.length <= n) return clean;
  const cut = clean.slice(0, n);
  return `${cut.slice(0, Math.max(cut.lastIndexOf(" "), n - 20))}…`;
}
