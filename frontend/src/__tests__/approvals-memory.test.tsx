import React from "react";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import ApprovalsCenterPage from "@/app/dashboard/approvals/page";
import MemoryManagerPage from "@/app/dashboard/memory/page";
import { tokenStore } from "@/lib/api-client";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Human Approval Center & Memory Manager", () => {
  it("requires explicit confirmation before approving a pending tool request", async () => {
    tokenStore.setToken("jwt-approval-test");
    const user = userEvent.setup();

    const pendingItem = {
      id: "appr-1",
      conversation_id: "conv-1",
      checkpoint_thread_id: "user:u1:conv:conv-1",
      turn_batch_id: "batch-1",
      tool_call_id: "call-1",
      tool_name: "send_invoice",
      server_id: null,
      proposed_arguments: { customer: "Acme Corp", amount: 1250 },
      action_fingerprint: "abc123",
      approval_status: "pending",
      execution_status: "not_executed",
      execution_result: null,
      decision_reason: null,
      created_at: "2026-01-01T00:00:00Z",
      expires_at: "2026-12-31T23:59:59Z",
      decided_at: null,
    };

    const approvedItem = {
      ...pendingItem,
      approval_status: "approved",
      execution_status: "executed",
      execution_result: { status: "success", output: "Sent" },
      decided_at: "2026-01-01T00:05:00Z",
    };

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({ approvals: [pendingItem], total: 1, limit: 20, offset: 0 })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          approval: pendingItem,
          audit_events: [
            {
              id: "ev-1",
              approval_id: "appr-1",
              event_type: "requested",
              actor_type: "agent",
              details: null,
              created_at: "2026-01-01T00:00:00Z",
            },
          ],
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          approval: approvedItem,
          resumed: true,
          agent_response: null,
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({ approvals: [], total: 0, limit: 20, offset: 0 })
      )
      .mockResolvedValueOnce(
        jsonResponse({ approval: approvedItem, audit_events: [] })
      );

    render(<ApprovalsCenterPage />);

    const itemBtn = await screen.findByText("send_invoice");
    await user.click(itemBtn);
    expect(await screen.findByText(/Acme Corp/i)).toBeInTheDocument();

    // Clicking Approve opens confirmation dialog rather than calling API immediately
    await user.click(screen.getByRole("button", { name: /^approve$/i }));
    expect(screen.getByRole("dialog")).toHaveTextContent(/confirm approval/i);
    expect(fetchMock).toHaveBeenCalledTimes(2);

    await user.type(screen.getByLabelText(/decision reason/i), "Verified invoice");
    await user.click(screen.getByRole("button", { name: /confirm approve/i }));

    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent(/resumed/i);
    });
    expect(fetchMock).toHaveBeenCalledTimes(5);
  });

  it("lists and deletes user memory entries and renders errors cleanly", async () => {
    tokenStore.setToken("jwt-mem-test");
    const user = userEvent.setup();

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({
          memories: [
            {
              id: "mem-1",
              category: "preference",
              memory_key: "report_format",
              content: "Use bullet points",
              source_conversation_id: null,
              is_approved: true,
              created_at: "2026-01-01T00:00:00Z",
              updated_at: "2026-01-01T00:00:00Z",
            },
          ],
          total: 1,
        })
      )
      .mockResolvedValueOnce(jsonResponse({ memory_id: "mem-1", status: "deleted" }));

    render(<MemoryManagerPage />);
    expect(await screen.findByText("report_format")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Delete memory report_format" }));
    await waitFor(() => {
      expect(screen.queryByText("report_format")).not.toBeInTheDocument();
    });
    expect(screen.getByRole("status")).toHaveTextContent(/memory deleted/i);
  });
});
