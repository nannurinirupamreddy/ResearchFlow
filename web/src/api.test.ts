import { describe, expect, it } from "vitest";
import { citeLabel, snippet, uploadProblem } from "./api";

describe("uploadProblem", () => {
  it("accepts a normal PDF", () => expect(uploadProblem({ name: "Paper.PDF", size: 1000 })).toBeNull());
  it("rejects other file types", () => expect(uploadProblem({ name: "notes.docx", size: 10 })).toMatch(/Only PDF/));
  it("rejects files over 20 MB and empty files", () => {
    expect(uploadProblem({ name: "big.pdf", size: 21 * 1024 * 1024 })).toMatch(/20 MB/);
    expect(uploadProblem({ name: "e.pdf", size: 0 })).toMatch(/empty/);
  });
});

describe("citeLabel", () => {
  it("shows file and 1-based page", () => expect(citeLabel({ file: "ai report.pdf", page: 3 })).toBe("ai report.pdf, p. 3"));
});

describe("snippet", () => {
  it("collapses whitespace and leaves short text alone", () => expect(snippet("a\n\n b  c")).toBe("a b c"));
  it("cuts long text at a word boundary with an ellipsis", () => {
    const s = snippet("word ".repeat(100), 50);
    expect(s.endsWith("…")).toBe(true);
    expect(s.length).toBeLessThanOrEqual(51);
    expect(s).not.toMatch(/wor…$/);
  });
});
