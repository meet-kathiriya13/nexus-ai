"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  FileText,
  Loader2,
  RefreshCw,
  Search,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { EmptyState, LoadingState, StatusBanner } from "@/components/StatusBanner";
import { ApiError, nexusApi } from "@/lib/api-client";
import type { DocumentItem, DocumentSearchResponse } from "@/lib/types";

const ALLOWED_EXTENSIONS = [".pdf", ".txt", ".docx"];
const MAX_CLIENT_BYTES = 20 * 1024 * 1024;

export default function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [loadingDocs, setLoadingDocs] = useState(true);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [searchQuery, setSearchQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [searchResult, setSearchResult] = useState<DocumentSearchResponse | null>(null);

  const fetchDocuments = useCallback(async () => {
    try {
      const res = await nexusApi.documents.list();
      setDocuments(res.documents);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load documents.");
    } finally {
      setLoadingDocs(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    const loadDocuments = async () => {
      try {
        const res = await nexusApi.documents.list();
        if (active) setDocuments(res.documents);
      } catch (err) {
        if (active) {
          setError(err instanceof ApiError ? err.message : "Failed to load documents.");
        }
      } finally {
        if (active) setLoadingDocs(false);
      }
    };
    void loadDocuments();
    return () => {
      active = false;
    };
  }, []);

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    setError(null);
    setStatusMessage(null);
    const lowerName = file.name.toLowerCase();
    if (!ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext))) {
      setError("Unsupported file type. Upload PDF, TXT, or DOCX files only.");
      return;
    }
    if (file.size === 0) {
      setError("File is empty.");
      return;
    }
    if (file.size > MAX_CLIENT_BYTES) {
      setError("File exceeds maximum allowed size (20 MB).");
      return;
    }

    setUploadProgress(0);
    try {
      const uploaded = await nexusApi.documents.upload(file, (pct) =>
        setUploadProgress(pct)
      );
      setUploadProgress(null);
      setStatusMessage(
        uploaded.deduplicated
          ? `"${uploaded.filename}" is already indexed (${uploaded.chunk_count} chunks).`
          : `Uploaded and indexed "${uploaded.filename}" (${uploaded.chunk_count} chunks).`
      );
      await fetchDocuments();
    } catch (err) {
      setUploadProgress(null);
      setError(err instanceof ApiError ? err.message : "Document upload failed.");
    }
  };

  const handleRefreshStatus = async (docId: string) => {
    try {
      const latest = await nexusApi.documents.status(docId);
      setDocuments((prev) =>
        prev.map((d) =>
          d.id === docId
            ? {
                ...d,
                status: latest.status,
                page_count: latest.page_count,
                chunk_count: latest.chunk_count,
                error_message: latest.error_message,
              }
            : d
        )
      );
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to refresh status.");
    }
  };

  const handleDelete = async (docId: string, filename: string) => {
    setError(null);
    try {
      await nexusApi.documents.remove(docId);
      setDocuments((prev) => prev.filter((d) => d.id !== docId));
      setStatusMessage(`Deleted "${filename}" and its vector embeddings.`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Document deletion failed.");
    }
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = searchQuery.trim();
    if (!trimmed || searching) return;
    setError(null);
    setSearching(true);
    try {
      const res = await nexusApi.documents.search({
        query: trimmed,
        generate_answer: true,
      });
      setSearchResult(res);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Semantic search failed.");
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600/10 text-indigo-600 dark:text-indigo-400">
            <FileText className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-xl font-bold">Document Intelligence (RAG)</h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Upload PDF, TXT, or DOCX files into user-isolated ChromaDB storage and search with grounded citations.
            </p>
          </div>
        </div>

        <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700">
          <UploadCloud className="h-4 w-4" />
          <span>Upload Document</span>
          <input
            type="file"
            accept=".pdf,.txt,.docx"
            onChange={handleFileChange}
            className="hidden"
          />
        </label>
      </div>

      {uploadProgress !== null ? (
        <div className="rounded-xl border border-indigo-200 bg-indigo-50 p-4 dark:border-indigo-900 dark:bg-indigo-950/40">
          <div className="mb-1.5 flex justify-between text-xs font-medium">
            <span>Uploading & embedding document...</span>
            <span>{uploadProgress}%</span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-indigo-200 dark:bg-indigo-900">
            <div
              className="h-full bg-indigo-600 transition-all"
              style={{ width: `${uploadProgress}%` }}
            />
          </div>
        </div>
      ) : null}

      {error ? <StatusBanner variant="error" message={error} /> : null}
      {statusMessage ? <StatusBanner variant="success" message={statusMessage} /> : null}

      {/* Semantic Search */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
        <h2 className="mb-3 text-sm font-semibold">Semantic Document Search</h2>
        <form onSubmit={handleSearch} className="flex flex-col gap-3 sm:flex-row">
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Ask a question grounded in your uploaded documents..."
            aria-label="Semantic search query"
            className="flex-1 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-950"
          />
          <button
            type="submit"
            disabled={searching || !searchQuery.trim()}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-slate-900 px-5 py-2.5 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-50 dark:bg-indigo-600 dark:hover:bg-indigo-700"
          >
            {searching ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
            <span>Search</span>
          </button>
        </form>

        {searchResult ? (
          <div className="mt-4 space-y-3 border-t border-slate-200 pt-4 dark:border-slate-800">
            <div className="rounded-lg bg-slate-50 p-4 text-sm dark:bg-slate-950">
              <p className="font-medium text-slate-900 dark:text-slate-100">
                {searchResult.answer}
              </p>
            </div>
            {searchResult.citations.length > 0 ? (
              <div className="grid gap-3 md:grid-cols-2">
                {searchResult.citations.map((cit, idx) => (
                  <div
                    key={`${cit.document_id}-${cit.chunk_index}-${idx}`}
                    className="rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-800"
                  >
                    <div className="flex items-center justify-between font-semibold">
                      <span>
                        {cit.filename} (p. {cit.page_number})
                      </span>
                      <span className="text-indigo-600 dark:text-indigo-400">
                        score {(cit.score * 100).toFixed(0)}%
                      </span>
                    </div>
                    <p className="mt-1.5 line-clamp-3 text-slate-600 dark:text-slate-400">
                      {cit.excerpt}
                    </p>
                  </div>
                ))}
              </div>
            ) : null}
          </div>
        ) : null}
      </div>

      {/* Document Inventory */}
      <div className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
          <h2 className="text-sm font-semibold">Uploaded Documents ({documents.length})</h2>
        </div>

        {loadingDocs ? (
          <LoadingState label="Loading documents..." />
        ) : documents.length === 0 ? (
          <div className="p-6">
            <EmptyState
              icon={FileText}
              title="No documents uploaded"
              description="Upload a PDF, TXT, or DOCX document above to enable grounded semantic search and agent RAG lookups."
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs dark:divide-slate-800">
              <thead className="bg-slate-50 dark:bg-slate-950">
                <tr>
                  <th className="px-4 py-3 font-semibold">Filename</th>
                  <th className="px-4 py-3 font-semibold">Type</th>
                  <th className="px-4 py-3 font-semibold">Status</th>
                  <th className="px-4 py-3 font-semibold">Pages / Chunks</th>
                  <th className="px-4 py-3 text-right font-semibold">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {documents.map((doc) => (
                  <tr key={doc.id}>
                    <td className="px-4 py-3 font-medium">{doc.filename}</td>
                    <td className="px-4 py-3 uppercase text-slate-500">{doc.file_type}</td>
                    <td className="px-4 py-3">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                          doc.status === "indexed"
                            ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                            : doc.status === "failed"
                            ? "bg-rose-500/15 text-rose-700 dark:text-rose-300"
                            : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                        }`}
                      >
                        {doc.status}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-slate-500">
                      {doc.page_count} pages · {doc.chunk_count} chunks
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => void handleRefreshStatus(doc.id)}
                          aria-label={`Refresh status for ${doc.filename}`}
                          className="rounded p-1.5 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
                        >
                          <RefreshCw className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleDelete(doc.id, doc.filename)}
                          aria-label={`Delete ${doc.filename}`}
                          className="rounded p-1.5 text-rose-600 hover:bg-rose-50 dark:hover:bg-rose-950/50"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
