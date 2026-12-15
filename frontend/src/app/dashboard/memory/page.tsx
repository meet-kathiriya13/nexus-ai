"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Brain, Plus, Trash2 } from "lucide-react";
import { EmptyState, LoadingState, StatusBanner } from "@/components/StatusBanner";
import { ApiError, nexusApi } from "@/lib/api-client";
import type { UserMemoryItem } from "@/lib/types";

export default function MemoryManagerPage() {
  const [memories, setMemories] = useState<UserMemoryItem[]>([]);
  const [categoryFilter, setCategoryFilter] = useState("all");
  const [category, setCategory] = useState("preference");
  const [memoryKey, setMemoryKey] = useState("");
  const [content, setContent] = useState("");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [banner, setBanner] = useState<{ variant: "error" | "success"; text: string } | null>(
    null
  );

  const loadMemories = useCallback(async () => {
    setLoading(true);
    try {
      const res = await nexusApi.memory.list();
      setMemories(res.memories);
    } catch (err) {
      setBanner({
        variant: "error",
        text: err instanceof ApiError ? err.message : "Failed to load user memories.",
      });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    const initMemories = async () => {
      try {
        const res = await nexusApi.memory.list();
        if (active) setMemories(res.memories);
      } catch (err) {
        if (active) {
          setBanner({
            variant: "error",
            text: err instanceof ApiError ? err.message : "Failed to load user memories.",
          });
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    void initMemories();
    return () => {
      active = false;
    };
  }, []);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!memoryKey.trim() || !content.trim() || saving) return;
    setSaving(true);
    setBanner(null);
    try {
      await nexusApi.memory.upsert({
        category,
        memory_key: memoryKey.trim(),
        content: content.trim(),
      });
      setMemoryKey("");
      setContent("");
      setBanner({ variant: "success", text: "Memory preference saved." });
      await loadMemories();
    } catch (err) {
      setBanner({
        variant: "error",
        text: err instanceof ApiError ? err.message : "Failed to save memory.",
      });
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (id: string) => {
    setBanner(null);
    try {
      await nexusApi.memory.remove(id);
      setMemories((prev) => prev.filter((m) => m.id !== id));
      setBanner({ variant: "success", text: "Memory deleted." });
    } catch (err) {
      setBanner({
        variant: "error",
        text: err instanceof ApiError ? err.message : "Failed to delete memory.",
      });
    }
  };

  const filtered =
    categoryFilter === "all"
      ? memories
      : memories.filter((m) => m.category === categoryFilter);

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div className="flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600/10 text-indigo-600 dark:text-indigo-400">
          <Brain className="h-5 w-5" />
        </div>
        <div>
          <h1 className="text-xl font-bold">Long-Term Memory Manager</h1>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Manage durable workflow preferences and project context. Secrets, API keys, and PII are blocked.
          </p>
        </div>
      </div>

      {banner ? <StatusBanner variant={banner.variant} message={banner.text} /> : null}

      <form
        onSubmit={handleSave}
        className="grid gap-3 rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900 md:grid-cols-12"
      >
        <div className="md:col-span-3">
          <label htmlFor="mem-cat" className="mb-1 block text-xs font-medium">
            Category
          </label>
          <select
            id="mem-cat"
            value={category}
            onChange={(e) => setCategory(e.target.value)}
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-950"
          >
            <option value="preference">preference</option>
            <option value="project_context">project_context</option>
            <option value="workflow_preference">workflow_preference</option>
          </select>
        </div>
        <div className="md:col-span-3">
          <label htmlFor="mem-key" className="mb-1 block text-xs font-medium">
            Key
          </label>
          <input
            id="mem-key"
            type="text"
            value={memoryKey}
            onChange={(e) => setMemoryKey(e.target.value)}
            placeholder="e.g., report_format"
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-950"
          />
        </div>
        <div className="md:col-span-4">
          <label htmlFor="mem-content" className="mb-1 block text-xs font-medium">
            Content
          </label>
          <input
            id="mem-content"
            type="text"
            value={content}
            onChange={(e) => setContent(e.target.value)}
            placeholder="Non-secret preference or project context..."
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-950"
          />
        </div>
        <div className="flex items-end md:col-span-2">
          <button
            type="submit"
            disabled={saving || !memoryKey.trim() || !content.trim()}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            <Plus className="h-4 w-4" />
            <span>Save</span>
          </button>
        </div>
      </form>

      <div className="flex gap-1.5">
        {["all", "preference", "project_context", "workflow_preference"].map((cat) => (
          <button
            key={cat}
            type="button"
            onClick={() => setCategoryFilter(cat)}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${
              categoryFilter === cat
                ? "bg-indigo-600 text-white"
                : "border border-slate-200 bg-white text-slate-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
            }`}
          >
            {cat}
          </button>
        ))}
      </div>

      {loading ? (
        <LoadingState label="Loading long-term memories..." />
      ) : filtered.length === 0 ? (
        <EmptyState
          icon={Brain}
          title="No durable memories found"
          description="Save preferences or project notes above so the NEXUS AI agent can personalize future responses."
        />
      ) : (
        <div className="grid gap-3 md:grid-cols-2">
          {filtered.map((mem) => (
            <div
              key={mem.id}
              className="flex items-start justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"
            >
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="rounded bg-indigo-500/15 px-2 py-0.5 text-[11px] font-semibold text-indigo-700 dark:text-indigo-300">
                    {mem.category}
                  </span>
                  <span className="truncate text-sm font-bold">{mem.memory_key}</span>
                </div>
                <p className="mt-2 text-xs text-slate-600 dark:text-slate-300">{mem.content}</p>
              </div>
              <button
                type="button"
                aria-label={`Delete memory ${mem.memory_key}`}
                onClick={() => void handleDelete(mem.id)}
                className="rounded p-1.5 text-rose-600 hover:bg-rose-50 dark:hover:bg-rose-950/50"
              >
                <Trash2 className="h-4 w-4" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
