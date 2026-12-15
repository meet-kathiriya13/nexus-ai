import React from "react";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import AgentDashboardPage from "@/app/dashboard/page";
import { streamDirectChat, tokenStore } from "@/lib/api-client";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Agent Chat & Conversation History", () => {
  it("loads conversation history, sends agent prompt, shows tool trace, and handles retry on API error", async () => {
    tokenStore.setToken("jwt-agent-test");
    const user = userEvent.setup();

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      // initial conversation list
      .mockResolvedValueOnce(
        jsonResponse({
          conversations: [
            {
              id: "conv-existing",
              external_key: null,
              title: "Q3 Revenue Check",
              summary: null,
              status: "active",
              message_count: 2,
              created_at: "2026-01-01T00:00:00Z",
              updated_at: "2026-01-01T00:00:00Z",
            },
          ],
          total: 1,
          limit: 30,
          offset: 0,
        })
      )
      // load existing conversation detail
      .mockResolvedValueOnce(
        jsonResponse({
          conversation: {
            id: "conv-existing",
            external_key: null,
            title: "Q3 Revenue Check",
            summary: null,
            status: "active",
            message_count: 2,
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
          },
          messages: [
            {
              id: "m-1",
              conversation_id: "conv-existing",
              role: "user",
              content: "Hi agent",
              model: null,
              tool_calls: null,
              usage: null,
              sequence_number: 1,
              created_at: "2026-01-01T00:00:00Z",
            },
            {
              id: "m-2",
              conversation_id: "conv-existing",
              role: "assistant",
              content: "Hello! How can I assist?",
              model: "gemini-2.5-flash",
              tool_calls: null,
              usage: null,
              sequence_number: 2,
              created_at: "2026-01-01T00:00:00Z",
            },
          ],
          total_messages: 2,
          limit: 100,
          offset: 0,
        })
      )
      // failed /agent/run call
      .mockResolvedValueOnce(
        jsonResponse({ error: { code: "ai_timeout", message: "Provider timed out." } }, 504)
      )
      // retry /agent/run succeeds
      .mockResolvedValueOnce(
        jsonResponse({
          conversation_id: "conv-existing",
          message: "250 * 4 = 1000.",
          model: "gemini-2.5-flash",
          status: "completed",
          iterations: 2,
          tools_used: [
            {
              tool_name: "calculator",
              call_id: "call_1",
              arguments: { expression: "250 * 4" },
              output: "1000",
              status: "success",
              duration_ms: 4.5,
            },
          ],
          usage: {
            available: true,
            input_tokens: 15,
            output_tokens: 10,
            total_tokens: 25,
            model: "gemini-2.5-flash",
          },
          pending_approval: null,
          created_at: "2026-01-01T00:00:00Z",
        })
      )
      // refresh conversation list
      .mockResolvedValueOnce(
        jsonResponse({ conversations: [], total: 0, limit: 30, offset: 0 })
      );

    render(<AgentDashboardPage />);

    const convBtn = await screen.findByText("Q3 Revenue Check");
    await user.click(convBtn);
    expect(await screen.findByText("Hello! How can I assist?")).toBeInTheDocument();

    await user.type(screen.getByLabelText(/agent prompt input/i), "Calculate 250 * 4");
    await user.click(screen.getByRole("button", { name: /send/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Provider timed out.");
    await user.click(screen.getByRole("button", { name: /retry/i }));

    expect(await screen.findByText("250 * 4 = 1000.")).toBeInTheDocument();
    await user.click(screen.getByText(/1 tool step\(s\) executed/i));
    expect(screen.getByText("calculator")).toBeInTheDocument();

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledTimes(5);
    });
  });

  it("parses multi-line SSE event and data frames from /chat/stream", async () => {
    tokenStore.setToken("jwt-stream-test");
    const sseBody =
      'event: start\ndata: {"conversation_id":"c1","model":"gemini-2.5-flash"}\n\n' +
      'event: chunk\ndata: {"delta":"Hello ","index":0}\n\n' +
      'event: chunk\ndata: {"delta":"NEXUS!","index":1}\n\n' +
      'event: done\ndata: {"conversation_id":"c1"}\n\n';

    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(sseBody));
        controller.close();
      },
    });
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } })
    );

    const chunks: string[] = [];
    let doneCalled = false;
    await streamDirectChat(
      { message: "hi" },
      {
        onChunk: (d) => chunks.push(d),
        onDone: () => {
          doneCalled = true;
        },
      }
    );

    expect(chunks.join("")).toBe("Hello NEXUS!");
    expect(doneCalled).toBe(true);
  });
});
