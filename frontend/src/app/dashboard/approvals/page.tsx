"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Check, Clock, ShieldCheck, X } from "lucide-react";
import { EmptyState, LoadingState, StatusBanner } from "@/components/StatusBanner";
import { ApiError, nexusApi } from "@/lib/api-client";
import type { ApprovalAuditEvent, ApprovalRequestItem } from "@/lib/types";

export default function ApprovalsCenterPage() {
  const [approvals, setApprovals] = useState<ApprovalRequestItem[]>([]);
  const [statusFilter, setStatusFilter] = useState<string>("pending");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<{
    approval: ApprovalRequestItem;
    audit_events: ApprovalAuditEvent[];
  } | null>(null);

  const [loading, setLoading] = useState(true);
  const [acting, setActing] = useState(false);
  const [confirmDecision, setConfirmDecision] = useState<"approve" | "reject" | null>(null);
  const [reason, setReason] = useState("");
  const [banner, setBanner] = useState<{ variant: "error" | "success"; text: string } | null>(
    null
  );

  const loadList = useCallback(async () => {
    setLoading(true);
    try {
      const res = await nexusApi.approvals.list(statusFilter === "all" ? undefined : statusFilter);
      setApprovals(res.approvals);
    } catch (err) {
      setBanner({
        variant: "error",
        text: err instanceof ApiError ? err.message : "Failed to load approvals.",
      });
    } finally {
      setLoading(false);
    }
  }, [statusFilter]);

  useEffect(() => {
    let active = true;
    const fetchInitial = async () => {
      try {
        const res = await nexusApi.approvals.list(
          statusFilter === "all" ? undefined : statusFilter
        );
        if (active) setApprovals(res.approvals);
      } catch (err) {
        if (active) {
          setBanner({
            variant: "error",
            text: err instanceof ApiError ? err.message : "Failed to load approvals.",
          });
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    void fetchInitial();
    return () => {
      active = false;
    };
  }, [statusFilter]);

  const inspectApproval = async (id: string) => {
    setSelectedId(id);
    try {
      const detail = await nexusApi.approvals.detail(id);
      setSelectedDetail(detail);
    } catch (err) {
      setBanner({
        variant: "error",
        text: err instanceof ApiError ? err.message : "Failed to load approval details.",
      });
    }
  };

  const executeConfirmedDecision = async () => {
    if (!selectedDetail || !confirmDecision) return;
    setActing(true);
    setBanner(null);
    try {
      const res =
        confirmDecision === "approve"
          ? await nexusApi.approvals.approve(selectedDetail.approval.id, reason)
          : await nexusApi.approvals.reject(selectedDetail.approval.id, reason);

      setConfirmDecision(null);
      setReason("");
      setBanner({
        variant: "success",
        text: res.resumed
          ? `Action ${res.approval.approval_status} and workflow resumed.`
          : `Action ${res.approval.approval_status} recorded.`,
      });
      await loadList();
      await inspectApproval(res.approval.id);
    } catch (err) {
      setConfirmDecision(null);
      setBanner({
        variant: "error",
        text: err instanceof ApiError ? err.message : "Approval action failed.",
      });
    } finally {
      setActing(false);
    }
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600/10 text-indigo-600 dark:text-indigo-400">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-xl font-bold">Human Approval Center</h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Review sensitive tool requests, verify arguments & expiry, and confirm execution.
            </p>
          </div>
        </div>

        <div className="flex gap-1.5">
          {["pending", "approved", "rejected", "expired", "all"].map((st) => (
            <button
              key={st}
              type="button"
              onClick={() => {
                if (st !== statusFilter) {
                  setLoading(true);
                  setStatusFilter(st);
                }
              }}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold capitalize ${
                statusFilter === st
                  ? "bg-indigo-600 text-white"
                  : "border border-slate-200 bg-white text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
              }`}
            >
              {st}
            </button>
          ))}
        </div>
      </div>

      {banner ? <StatusBanner variant={banner.variant} message={banner.text} /> : null}

      <div className="grid gap-4 lg:grid-cols-12">
        <div className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900 lg:col-span-5">
          <div className="border-b border-slate-200 px-4 py-3 text-sm font-semibold dark:border-slate-800">
            Requests ({approvals.length})
          </div>
          {loading ? (
            <LoadingState label="Loading approval queue..." />
          ) : approvals.length === 0 ? (
            <div className="p-4">
              <EmptyState
                icon={ShieldCheck}
                title="No matching approval requests"
                description="Sensitive tool invocations paused by LangGraph will appear here."
              />
            </div>
          ) : (
            <ul className="divide-y divide-slate-100 dark:divide-slate-800">
              {approvals.map((item) => (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={() => void inspectApproval(item.id)}
                    className={`w-full px-4 py-3 text-left transition ${
                      selectedId === item.id
                        ? "bg-indigo-50 dark:bg-indigo-950/40"
                        : "hover:bg-slate-50 dark:hover:bg-slate-800/50"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-semibold">{item.tool_name}</span>
                      <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-semibold uppercase dark:bg-slate-800">
                        {item.approval_status}
                      </span>
                    </div>
                    <p className="mt-1 flex items-center gap-1 text-[11px] text-slate-500">
                      <Clock className="h-3 w-3" />
                      Expires {new Date(item.expires_at).toLocaleString()}
                    </p>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900 lg:col-span-7">
          {!selectedDetail ? (
            <EmptyState
              icon={ShieldCheck}
              title="Select an approval request"
              description="Inspect proposed tool arguments, cryptographic action fingerprint, expiration, and audit trail before confirming."
            />
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3 dark:border-slate-800">
                <div>
                  <h2 className="text-base font-bold">{selectedDetail.approval.tool_name}</h2>
                  <p className="text-xs text-slate-500">
                    Status: {selectedDetail.approval.approval_status} · Execution:{" "}
                    {selectedDetail.approval.execution_status}
                  </p>
                </div>

                {selectedDetail.approval.approval_status === "pending" ? (
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => setConfirmDecision("reject")}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-rose-300 px-3.5 py-2 text-xs font-semibold text-rose-700 hover:bg-rose-50 dark:border-rose-800 dark:text-rose-300 dark:hover:bg-rose-950/40"
                    >
                      <X className="h-3.5 w-3.5" />
                      <span>Reject</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmDecision("approve")}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-700"
                    >
                      <Check className="h-3.5 w-3.5" />
                      <span>Approve</span>
                    </button>
                  </div>
                ) : null}
              </div>

              <div>
                <h3 className="mb-1.5 text-xs font-semibold uppercase text-slate-500">
                  Proposed Arguments
                </h3>
                <pre className="overflow-x-auto rounded-lg bg-slate-950 p-3 text-xs text-slate-200">
                  <code>
                    {JSON.stringify(selectedDetail.approval.proposed_arguments, null, 2)}
                  </code>
                </pre>
              </div>

              {selectedDetail.approval.execution_result ? (
                <div>
                  <h3 className="mb-1.5 text-xs font-semibold uppercase text-slate-500">
                    Execution Result
                  </h3>
                  <pre className="overflow-x-auto rounded-lg bg-slate-950 p-3 text-xs text-emerald-300">
                    <code>
                      {JSON.stringify(selectedDetail.approval.execution_result, null, 2)}
                    </code>
                  </pre>
                </div>
              ) : null}

              <div>
                <h3 className="mb-2 text-xs font-semibold uppercase text-slate-500">
                  Audit Timeline
                </h3>
                <ul className="space-y-1.5 text-xs">
                  {selectedDetail.audit_events.map((evt) => (
                    <li
                      key={evt.id}
                      className="flex items-center justify-between rounded border border-slate-100 px-3 py-2 dark:border-slate-800"
                    >
                      <span className="font-medium">
                        {evt.event_type} ({evt.actor_type})
                      </span>
                      <span className="text-slate-500">
                        {new Date(evt.created_at).toLocaleString()}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Explicit Confirmation Dialog */}
      {confirmDecision && selectedDetail ? (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="confirm-approval-title"
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4"
        >
          <div className="w-full max-w-md rounded-2xl border border-slate-200 bg-white p-6 shadow-2xl dark:border-slate-800 dark:bg-slate-900">
            <h2 id="confirm-approval-title" className="text-base font-bold">
              Confirm {confirmDecision === "approve" ? "Approval" : "Rejection"}
            </h2>
            <p className="mt-1.5 text-xs text-slate-600 dark:text-slate-300">
              Are you sure you want to <strong>{confirmDecision}</strong> tool{" "}
              <code>{selectedDetail.approval.tool_name}</code>? This decision is audited and final.
            </p>
            <input
              type="text"
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              placeholder="Optional decision reason..."
              aria-label="Decision reason"
              className="mt-4 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-950"
            />
            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                disabled={acting}
                onClick={() => setConfirmDecision(null)}
                className="rounded-lg border border-slate-300 px-4 py-2 text-xs font-semibold dark:border-slate-700"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={acting}
                onClick={() => void executeConfirmedDecision()}
                className={`rounded-lg px-4 py-2 text-xs font-semibold text-white ${
                  confirmDecision === "approve"
                    ? "bg-emerald-600 hover:bg-emerald-700"
                    : "bg-rose-600 hover:bg-rose-700"
                }`}
              >
                {acting ? "Processing..." : `Confirm ${confirmDecision}`}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
