"use client";

import React, { useState } from "react";
import { BarChart3, Database, Loader2, Play } from "lucide-react";
import { EmptyState, StatusBanner } from "@/components/StatusBanner";
import { ApiError, nexusApi } from "@/lib/api-client";
import type { AgentRunResponse, ToolExecutionStep } from "@/lib/types";

interface ParsedBIData {
  sqlQuery: string | null;
  columns: string[];
  rows: Record<string, unknown>[];
}

function parseBIToolOutputs(toolsUsed: ToolExecutionStep[]): ParsedBIData {
  let sqlQuery: string | null = null;
  let rows: Record<string, unknown>[] = [];
  let columns: string[] = [];

  for (const step of toolsUsed) {
    if (typeof step.arguments?.sql_query === "string") {
      sqlQuery = step.arguments.sql_query;
    } else if (typeof step.arguments?.query === "string" && !sqlQuery) {
      sqlQuery = step.arguments.query;
    }

    try {
      const parsed = JSON.parse(step.output) as Record<string, unknown>;
      if (typeof parsed.sql === "string") {
        sqlQuery = parsed.sql;
      }
      if (typeof parsed.generated_sql === "string") {
        sqlQuery = parsed.generated_sql;
      }
      if (Array.isArray(parsed.rows) && parsed.rows.length > 0) {
        rows = parsed.rows.filter(
          (item): item is Record<string, unknown> =>
            typeof item === "object" && item !== null
        );
      }
      if (Array.isArray(parsed.columns)) {
        columns = parsed.columns.map(String);
      }
    } catch {
      // Output may be prose rather than JSON
    }
  }

  if (columns.length === 0 && rows.length > 0) {
    columns = Object.keys(rows[0]);
  }
  return { sqlQuery, columns, rows };
}

export default function BusinessAnalyticsPage() {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<AgentRunResponse | null>(null);
  const [parsedBI, setParsedBI] = useState<ParsedBIData | null>(null);

  const runBusinessQuery = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || loading) return;

    setError(null);
    setLoading(true);
    try {
      const res = await nexusApi.agent.run({
        message: trimmed,
        system_instruction:
          "Answer using read-only Business Intelligence tools (`ask_business_data`, `inspect_table_schema`, `list_database_tables`, or `execute_readonly_sql`). Never attempt write operations. Explain results concisely.",
      });
      setResponse(res);
      setParsedBI(parseBIToolOutputs(res.tools_used));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to run analytics query.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <div className="flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600/10 text-indigo-600 dark:text-indigo-400">
          <BarChart3 className="h-5 w-5" />
        </div>
        <div>
          <h1 className="text-xl font-bold">Business Intelligence (Read-Only)</h1>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Natural-language PostgreSQL analytics enforced through read-only SQL validation.
          </p>
        </div>
      </div>

      <form
        onSubmit={runBusinessQuery}
        className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      >
        <label
          htmlFor="bi-question"
          className="mb-2 block text-xs font-semibold uppercase tracking-wide text-slate-500"
        >
          Ask a Business Data Question
        </label>
        <div className="flex flex-col gap-3 sm:flex-row">
          <input
            id="bi-question"
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="e.g., What is total order revenue across all completed orders?"
            className="flex-1 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-950"
          />
          <button
            type="submit"
            disabled={loading || !question.trim()}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            <span>Analyze</span>
          </button>
        </div>
      </form>

      {error ? <StatusBanner variant="error" message={error} /> : null}

      {!response && !loading ? (
        <EmptyState
          icon={Database}
          title="No analytics query run yet"
          description="Submit a natural-language question above to inspect generated read-only SQL, result rows, and an executive summary."
        />
      ) : null}

      {response ? (
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="mb-2 text-sm font-semibold text-slate-800 dark:text-slate-100">
              Grounded Summary
            </h2>
            <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-700 dark:text-slate-300">
              {response.message}
            </p>
          </div>

          {parsedBI?.sqlQuery ? (
            <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
              <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                Executed Read-Only SQL
              </h2>
              <pre className="overflow-x-auto rounded-lg bg-slate-950 p-3.5 text-xs text-emerald-300">
                <code>{parsedBI.sqlQuery}</code>
              </pre>
            </div>
          ) : null}

          {parsedBI && parsedBI.rows.length > 0 ? (
            <div className="overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
              <div className="border-b border-slate-200 px-5 py-3 dark:border-slate-800">
                <h2 className="text-sm font-semibold">
                  Query Results ({parsedBI.rows.length} rows)
                </h2>
              </div>
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs dark:divide-slate-800">
                  <thead className="bg-slate-50 dark:bg-slate-950">
                    <tr>
                      {parsedBI.columns.map((col) => (
                        <th key={col} className="px-4 py-2.5 font-semibold text-slate-600 dark:text-slate-300">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                    {parsedBI.rows.map((row, rIdx) => (
                      <tr key={rIdx} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                        {parsedBI.columns.map((col) => (
                          <td key={col} className="whitespace-nowrap px-4 py-2.5 text-slate-700 dark:text-slate-300">
                            {row[col] === null || row[col] === undefined ? "—" : String(row[col])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
