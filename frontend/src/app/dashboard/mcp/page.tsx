"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Activity, BookOpen, Plug, Terminal, Wrench } from "lucide-react";
import { EmptyState, LoadingState, StatusBanner } from "@/components/StatusBanner";
import { ApiError, nexusApi } from "@/lib/api-client";
import type {
  MCPPromptInfo,
  MCPResourceInfo,
  MCPServerHealth,
  MCPServerInfo,
  MCPToolInfo,
} from "@/lib/types";

async function fetchMcpSnapshot() {
  const [srvRes, toolRes, resRes, promptRes] = await Promise.all([
    nexusApi.mcp.servers(),
    nexusApi.mcp.tools(),
    nexusApi.mcp.resources(),
    nexusApi.mcp.prompts(),
  ]);
  const healthPairs = await Promise.all(
    srvRes.servers.map(async (srv) => {
      const h = await nexusApi.mcp.health(srv.server_id);
      return [srv.server_id, h] as const;
    })
  );
  return {
    servers: srvRes.servers,
    tools: toolRes.tools,
    resources: resRes.resources,
    prompts: promptRes.prompts,
    healthMap: Object.fromEntries(healthPairs),
  };
}

export default function MCPDashboardPage() {
  const [servers, setServers] = useState<MCPServerInfo[]>([]);
  const [tools, setTools] = useState<MCPToolInfo[]>([]);
  const [resources, setResources] = useState<MCPResourceInfo[]>([]);
  const [prompts, setPrompts] = useState<MCPPromptInfo[]>([]);
  const [healthMap, setHealthMap] = useState<Record<string, MCPServerHealth>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadMCP = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchMcpSnapshot();
      setServers(data.servers);
      setTools(data.tools);
      setResources(data.resources);
      setPrompts(data.prompts);
      setHealthMap(data.healthMap);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to inspect MCP servers.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    const initMCP = async () => {
      try {
        const data = await fetchMcpSnapshot();
        if (!active) return;
        setServers(data.servers);
        setTools(data.tools);
        setResources(data.resources);
        setPrompts(data.prompts);
        setHealthMap(data.healthMap);
      } catch (err) {
        if (active) {
          setError(err instanceof ApiError ? err.message : "Failed to inspect MCP servers.");
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    void initMCP();
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600/10 text-indigo-600 dark:text-indigo-400">
            <Plug className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-xl font-bold">MCP Integrations & Discovery</h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Read-only inspection of allowlisted, policy-approved Model Context Protocol servers.
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => void loadMCP()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3.5 py-2 text-xs font-semibold hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
        >
          <Activity className="h-3.5 w-3.5" />
          <span>Refresh Health</span>
        </button>
      </div>

      {error ? <StatusBanner variant="error" message={error} onRetry={() => void loadMCP()} /> : null}

      {loading ? (
        <LoadingState label="Discovering MCP servers and capabilities..." />
      ) : servers.length === 0 ? (
        <EmptyState
          icon={Plug}
          title="No MCP servers configured"
          description="Enable MCP_ENABLED and internal or allowlisted external MCP servers in backend configuration."
        />
      ) : (
        <>
          <div className="grid gap-4 md:grid-cols-2">
            {servers.map((srv) => {
              const health = healthMap[srv.server_id];
              const isHealthy = health?.status === "healthy";
              return (
                <div
                  key={srv.server_id}
                  className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <h2 className="text-sm font-bold">{srv.server_id}</h2>
                      <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                        {srv.description}
                      </p>
                    </div>
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                        isHealthy
                          ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                          : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                      }`}
                    >
                      {health?.status || (srv.enabled ? "configured" : "disabled")}
                    </span>
                  </div>

                  <div className="mt-4 flex flex-wrap gap-2 text-[11px] text-slate-600 dark:text-slate-300">
                    <span className="rounded bg-slate-100 px-2 py-0.5 dark:bg-slate-800">
                      transport: {srv.transport}
                    </span>
                    <span className="rounded bg-slate-100 px-2 py-0.5 dark:bg-slate-800">
                      {srv.is_external ? "external" : "internal"}
                    </span>
                    <span className="rounded bg-slate-100 px-2 py-0.5 dark:bg-slate-800">
                      approved: {String(srv.approved)}
                    </span>
                    {health?.latency_ms !== null && health?.latency_ms !== undefined ? (
                      <span className="rounded bg-slate-100 px-2 py-0.5 dark:bg-slate-800">
                        {health.latency_ms.toFixed(1)} ms
                      </span>
                    ) : null}
                  </div>

                  {health?.detail && !isHealthy ? (
                    <p className="mt-3 rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-700 dark:bg-rose-950/40 dark:text-rose-300">
                      {health.detail}
                    </p>
                  ) : null}
                </div>
              );
            })}
          </div>

          <div className="grid gap-4 lg:grid-cols-3">
            <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center gap-2 text-sm font-semibold">
                <Wrench className="h-4 w-4 text-indigo-500" />
                <span>Discovered Tools ({tools.length})</span>
              </div>
              <ul className="space-y-2.5 text-xs">
                {tools.map((t) => (
                  <li key={t.agent_tool_name} className="rounded-lg border border-slate-100 p-2.5 dark:border-slate-800">
                    <p className="font-semibold">{t.name}</p>
                    <p className="mt-0.5 text-slate-500 dark:text-slate-400">{t.description}</p>
                  </li>
                ))}
              </ul>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center gap-2 text-sm font-semibold">
                <BookOpen className="h-4 w-4 text-indigo-500" />
                <span>Resources ({resources.length})</span>
              </div>
              <ul className="space-y-2.5 text-xs">
                {resources.map((r) => (
                  <li key={r.uri} className="rounded-lg border border-slate-100 p-2.5 dark:border-slate-800">
                    <p className="font-semibold">{r.name}</p>
                    <p className="font-mono text-[11px] text-indigo-500">{r.uri}</p>
                    <p className="mt-0.5 text-slate-500 dark:text-slate-400">{r.description}</p>
                  </li>
                ))}
              </ul>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center gap-2 text-sm font-semibold">
                <Terminal className="h-4 w-4 text-indigo-500" />
                <span>Prompt Templates ({prompts.length})</span>
              </div>
              <ul className="space-y-2.5 text-xs">
                {prompts.map((p) => (
                  <li key={`${p.server_id}-${p.name}`} className="rounded-lg border border-slate-100 p-2.5 dark:border-slate-800">
                    <p className="font-semibold">{p.name}</p>
                    <p className="mt-0.5 text-slate-500 dark:text-slate-400">{p.description}</p>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
