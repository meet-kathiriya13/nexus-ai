"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Bot,
  ChevronDown,
  ChevronUp,
  Loader2,
  MessageSquarePlus,
  Send,
  ShieldAlert,
  Sparkles,
  Trash2,
  Wrench,
} from "lucide-react";
import { EmptyState, LoadingState, StatusBanner } from "@/components/StatusBanner";
import { ApiError, nexusApi, streamDirectChat } from "@/lib/api-client";
import type {
  ConversationMessage,
  ConversationSummary,
  PendingApprovalPayload,
  TokenUsage,
  ToolExecutionStep,
} from "@/lib/types";

interface UiMessage {
  id: string;
  role: "user" | "assistant" | string;
  content: string;
  tool_calls?: ToolExecutionStep[] | null;
  usage?: TokenUsage | null;
  pending_approval?: PendingApprovalPayload | null;
  status?: string;
}

export default function AgentDashboardPage() {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [input, setInput] = useState("");
  const [useDirectStream, setUseDirectStream] = useState(false);

  const [loadingList, setLoadingList] = useState(true);
  const [loadingThread, setLoadingThread] = useState(false);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastFailedPrompt, setLastFailedPrompt] = useState<string | null>(null);
  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({});

  const loadConversations = useCallback(async () => {
    try {
      const res = await nexusApi.conversations.list(30, 0);
      setConversations(res.conversations);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load conversations.");
    } finally {
      setLoadingList(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    const initConversations = async () => {
      try {
        const res = await nexusApi.conversations.list(30, 0);
        if (active) setConversations(res.conversations);
      } catch (err) {
        if (active) {
          setError(err instanceof ApiError ? err.message : "Failed to load conversations.");
        }
      } finally {
        if (active) setLoadingList(false);
      }
    };
    void initConversations();
    return () => {
      active = false;
    };
  }, []);

  const selectConversation = async (convId: string) => {
    setError(null);
    setActiveConversationId(convId);
    setLoadingThread(true);
    try {
      const detail = await nexusApi.conversations.detail(convId);
      setMessages(
        detail.messages.map((m: ConversationMessage) => ({
          id: m.id,
          role: m.role,
          content: m.content,
          tool_calls: m.tool_calls,
          usage: m.usage,
        }))
      );
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load conversation history.");
    } finally {
      setLoadingThread(false);
    }
  };

  const handleNewConversation = () => {
    setActiveConversationId(null);
    setMessages([]);
    setError(null);
    setLastFailedPrompt(null);
  };

  const handleDeleteConversation = async (convId: string) => {
    try {
      await nexusApi.conversations.remove(convId);
      setConversations((prev) => prev.filter((c) => c.id !== convId));
      if (activeConversationId === convId) {
        handleNewConversation();
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Unable to delete conversation.");
    }
  };

  const sendMessage = async (promptText: string) => {
    const trimmed = promptText.trim();
    if (!trimmed || sending) return;

    setError(null);
    setLastFailedPrompt(null);
    setSending(true);

    const optimisticUser: UiMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      content: trimmed,
    };
    setMessages((prev) => [...prev, optimisticUser]);
    setInput("");

    try {
      if (useDirectStream) {
        const streamMsgId = `stream-${Date.now()}`;
        setMessages((prev) => [
          ...prev,
          { id: streamMsgId, role: "assistant", content: "" },
        ]);
        await streamDirectChat(
          { message: trimmed, conversation_id: activeConversationId },
          {
            onChunk: (delta) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === streamMsgId ? { ...m, content: m.content + delta } : m
                )
              );
            },
          }
        );
      } else {
        const res = await nexusApi.agent.run({
          message: trimmed,
          conversation_id: activeConversationId,
        });
        setActiveConversationId(res.conversation_id);
        setMessages((prev) => [
          ...prev,
          {
            id: `assistant-${Date.now()}`,
            role: "assistant",
            content: res.message,
            tool_calls: res.tools_used,
            usage: res.usage,
            pending_approval: res.pending_approval,
            status: res.status,
          },
        ]);
        await loadConversations();
      }
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "Agent request failed.";
      setError(msg);
      setLastFailedPrompt(trimmed);
    } finally {
      setSending(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void sendMessage(input);
  };

  return (
    <div className="grid h-[calc(100vh-5rem)] grid-cols-1 gap-4 lg:grid-cols-12">
      {/* Conversation Sidebar */}
      <section className="flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900 lg:col-span-4 xl:col-span-3">
        <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3 dark:border-slate-800">
          <h2 className="text-sm font-semibold">Conversations</h2>
          <button
            type="button"
            onClick={handleNewConversation}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-700"
          >
            <MessageSquarePlus className="h-3.5 w-3.5" />
            <span>New Chat</span>
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-2">
          {loadingList ? (
            <LoadingState label="Loading conversations..." />
          ) : conversations.length === 0 ? (
            <div className="p-4 text-center text-xs text-slate-500 dark:text-slate-400">
              No saved conversations yet. Start a prompt to create one.
            </div>
          ) : (
            <ul className="space-y-1">
              {conversations.map((conv) => {
                const selected = conv.id === activeConversationId;
                return (
                  <li
                    key={conv.id}
                    className={`group flex items-center justify-between rounded-lg px-3 py-2 text-xs transition ${
                      selected
                        ? "bg-indigo-50 text-indigo-900 dark:bg-indigo-950/60 dark:text-indigo-200"
                        : "text-slate-700 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800/70"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => void selectConversation(conv.id)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <p className="truncate font-medium">{conv.title}</p>
                      <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
                        {conv.message_count} msgs · {conv.status}
                      </p>
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete conversation ${conv.title}`}
                      onClick={() => void handleDeleteConversation(conv.id)}
                      className="ml-2 rounded p-1 text-slate-400 opacity-0 hover:bg-rose-50 hover:text-rose-600 group-hover:opacity-100 dark:hover:bg-rose-950/60"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </section>

      {/* Main Chat Pane */}
      <section className="flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900 lg:col-span-8 xl:col-span-9">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
          <div className="flex items-center gap-2.5">
            <Bot className="h-5 w-5 text-indigo-500" />
            <div>
              <h1 className="text-base font-bold">NEXUS Autonomous Agent</h1>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                LangGraph multi-tool workspace with BI, RAG, MCP, Memory & HITL checkpoints
              </p>
            </div>
          </div>

          <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
            <input
              type="checkbox"
              checked={useDirectStream}
              onChange={(e) => setUseDirectStream(e.target.checked)}
              className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            <span>Direct Gemini SSE Stream (no agent tools, DB history, or HITL)</span>
          </label>
        </div>

        {error ? (
          <div className="border-b border-slate-200 p-3 dark:border-slate-800">
            <StatusBanner
              variant="error"
              message={error}
              onRetry={
                lastFailedPrompt ? () => void sendMessage(lastFailedPrompt) : undefined
              }
            />
          </div>
        ) : null}

        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          {loadingThread ? (
            <LoadingState label="Restoring persisted conversation..." />
          ) : messages.length === 0 ? (
            <EmptyState
              icon={Sparkles}
              title="Start a NEXUS AI Workflow"
              description="Ask business analytics questions, search uploaded documents, invoke MCP tools, or run operations requiring human approval."
            />
          ) : (
            messages.map((msg) => {
              const isUser = msg.role === "user";
              const isExpanded = Boolean(expandedTools[msg.id]);
              return (
                <div
                  key={msg.id}
                  className={`flex flex-col ${isUser ? "items-end" : "items-start"}`}
                >
                  <div
                    className={`max-w-3xl rounded-2xl px-4 py-3 text-sm ${
                      isUser
                        ? "bg-indigo-600 text-white"
                        : "border border-slate-200 bg-slate-50 text-slate-900 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-100"
                    }`}
                  >
                    <p className="whitespace-pre-wrap leading-relaxed">{msg.content}</p>

                    {msg.status === "approval_required" && msg.pending_approval ? (
                      <div className="mt-3 rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-800/60 dark:bg-amber-950/50 dark:text-amber-200">
                        <div className="flex items-center justify-between gap-2">
                          <span className="flex items-center gap-1.5 font-semibold">
                            <ShieldAlert className="h-4 w-4" />
                            Human Approval Required
                          </span>
                          <Link
                            href="/dashboard/approvals"
                            className="rounded bg-amber-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-amber-700"
                          >
                            Review in Approval Center
                          </Link>
                        </div>
                      </div>
                    ) : null}

                    {msg.tool_calls && msg.tool_calls.length > 0 ? (
                      <div className="mt-3 border-t border-slate-200 pt-2 dark:border-slate-800">
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedTools((prev) => ({ ...prev, [msg.id]: !isExpanded }))
                          }
                          className="flex items-center gap-1.5 text-xs font-medium text-indigo-600 dark:text-indigo-400"
                        >
                          <Wrench className="h-3.5 w-3.5" />
                          <span>{msg.tool_calls.length} tool step(s) executed</span>
                          {isExpanded ? (
                            <ChevronUp className="h-3.5 w-3.5" />
                          ) : (
                            <ChevronDown className="h-3.5 w-3.5" />
                          )}
                        </button>
                        {isExpanded ? (
                          <div className="mt-2 space-y-2">
                            {msg.tool_calls.map((step, idx) => (
                              <div
                                key={`${step.call_id}-${idx}`}
                                className="rounded-lg border border-slate-200 bg-white p-2.5 text-xs dark:border-slate-800 dark:bg-slate-900"
                              >
                                <div className="flex items-center justify-between">
                                  <span className="font-semibold text-slate-800 dark:text-slate-200">
                                    {step.tool_name}
                                  </span>
                                  <span className="text-[11px] text-slate-500">
                                    {step.status} · {step.duration_ms.toFixed(0)} ms
                                  </span>
                                </div>
                                <p className="mt-1 line-clamp-3 font-mono text-[11px] text-slate-600 dark:text-slate-400">
                                  {step.output}
                                </p>
                              </div>
                            ))}
                          </div>
                        ) : null}
                      </div>
                    ) : null}

                    {msg.usage?.available ? (
                      <p className="mt-2 text-[11px] text-slate-400">
                        Tokens: {msg.usage.total_tokens ?? "—"} ({msg.usage.model})
                      </p>
                    ) : null}
                  </div>
                </div>
              );
            })
          )}
          {sending ? (
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <Loader2 className="h-4 w-4 animate-spin text-indigo-500" />
              <span>Agent reasoning in progress...</span>
            </div>
          ) : null}
        </div>

        <form
          onSubmit={handleSubmit}
          className="flex items-center gap-2 border-t border-slate-200 p-4 dark:border-slate-800"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask NEXUS AI to analyze data, search documents, or execute workflows..."
            aria-label="Agent prompt input"
            className="flex-1 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 dark:border-slate-700 dark:bg-slate-950"
          />
          <button
            type="submit"
            disabled={sending || !input.trim()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            <span>Send</span>
          </button>
        </form>
      </section>
    </div>
  );
}
