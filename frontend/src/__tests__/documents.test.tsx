import React from "react";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import DocumentsPage from "@/app/dashboard/documents/page";
import { nexusApi, tokenStore } from "@/lib/api-client";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Document Intelligence UI", () => {
  it("validates unsupported files, uploads valid documents, runs cited search, and deletes documents", async () => {
    tokenStore.setToken("jwt-docs-test");
    const user = userEvent.setup();

    const docRecord = {
      id: "doc-1",
      filename: "revenue.txt",
      file_type: "txt",
      mime_type: "text/plain",
      file_size_bytes: 120,
      status: "indexed",
      page_count: 1,
      chunk_count: 2,
      embedding_model: "models/gemini-embedding-001",
      error_message: null,
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
    };

    const uploadSpy = vi
      .spyOn(nexusApi.documents, "upload")
      .mockResolvedValueOnce({ ...docRecord, deduplicated: false });

    vi.spyOn(globalThis, "fetch")
      // initial document list (empty)
      .mockResolvedValueOnce(jsonResponse({ documents: [], total: 0 }))
      // refresh list after upload
      .mockResolvedValueOnce(jsonResponse({ documents: [docRecord], total: 1 }))
      // semantic search response
      .mockResolvedValueOnce(
        jsonResponse({
          query: "What is annual revenue?",
          found_context: true,
          answer: "Annual revenue is 1250000 [revenue.txt, p. 1].",
          citations: [
            {
              document_id: "doc-1",
              filename: "revenue.txt",
              page_number: 1,
              chunk_index: 0,
              score: 0.94,
              excerpt: "Annual revenue: 1250000",
            },
          ],
          usage: null,
        })
      )
      // delete document response
      .mockResolvedValueOnce(
        jsonResponse({ deleted: true, document_id: "doc-1", vectors_deleted: 2 })
      );

    const { container } = render(<DocumentsPage />);
    expect(await screen.findByText(/no documents uploaded/i)).toBeInTheDocument();

    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;
    expect(fileInput).toBeTruthy();

    // Unsupported file extension rejected on client
    const noAcceptUser = userEvent.setup({ applyAccept: false });
    const badFile = new File(["malware"], "script.exe", { type: "application/octet-stream" });
    await noAcceptUser.upload(fileInput, badFile);
    expect(await screen.findByRole("alert")).toHaveTextContent(/unsupported file type/i);
    expect(uploadSpy).not.toHaveBeenCalled();

    // Valid TXT upload
    const validFile = new File(["Annual revenue: 1250000"], "revenue.txt", {
      type: "text/plain",
    });
    await user.upload(fileInput, validFile);

    expect(await screen.findByText(/uploaded and indexed "revenue.txt"/i)).toBeInTheDocument();
    expect(await screen.findByText("revenue.txt")).toBeInTheDocument();

    // Semantic Search with citation rendering
    await user.type(screen.getByLabelText(/semantic search query/i), "What is annual revenue?");
    await user.click(screen.getByRole("button", { name: /^search$/i }));
    expect(await screen.findByText(/annual revenue is 1250000/i)).toBeInTheDocument();
    expect(screen.getByText(/revenue\.txt \(p\. 1\)/i)).toBeInTheDocument();

    // Delete document
    await user.click(screen.getByRole("button", { name: "Delete revenue.txt" }));
    await waitFor(() => {
      expect(screen.getByText(/deleted "revenue.txt"/i)).toBeInTheDocument();
    });
  });
});
