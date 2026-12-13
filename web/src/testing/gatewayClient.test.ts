import { describe, expect, it, vi } from "vitest";
import {
  buildWebSocketUrl,
  GatewayRpcError,
  HermesGatewayClient,
  normalizeAgentEvent,
  parseOpenAiSseData,
  type WebSocketLike,
} from "@/api/gatewayClient";
import type { GatewayEventNotification, RpcRequest } from "@/api/types";

class MockWebSocket implements WebSocketLike {
  readyState = 0;
  onopen: ((event: Event) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  readonly sent: string[] = [];
  readonly url: string;

  constructor(url: string) {
    this.url = url;
  }

  open(): void {
    this.readyState = 1;
    this.onopen?.(new Event("open"));
  }

  fail(): void {
    this.readyState = 3;
    this.onerror?.(new Event("error"));
    this.onclose?.(new CloseEvent("close"));
  }

  emitServerJson(payload: unknown): void {
    this.onmessage?.(new MessageEvent("message", { data: JSON.stringify(payload) }));
  }

  send(data: string): void {
    this.sent.push(data);
  }

  close(): void {
    this.readyState = 3;
  }
}

describe("HermesGatewayClient", () => {
  it("frames JSON-RPC 2.0 requests, resolves responses, and rejects structured RPC errors", async () => {
    const sockets: MockWebSocket[] = [];
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      bearerToken: "secret-test-token",
      webSocketFactory: (url) => {
        const ws = new MockWebSocket(url);
        sockets.push(ws);
        queueMicrotask(() => ws.open());
        return ws;
      },
    });

    await client.connect();
    expect(sockets).toHaveLength(1);
    const ws = sockets[0];
    expect(ws).toBeDefined();
    expect(ws?.url).toBe("ws://127.0.0.1:8787/ws");
    // Security invariant: bearer token must never appear in WebSocket URL
    expect(ws?.url).not.toContain("secret-test-token");
    expect(ws?.url).not.toContain("?");

    const healthPromise = client.rpcHealth();
    const healthFrame = JSON.parse(ws?.sent[0] ?? "{}") as RpcRequest;
    expect(healthFrame).toEqual({
      jsonrpc: "2.0",
      id: 1,
      method: "health",
      params: {},
    });
    ws?.emitServerJson({
      jsonrpc: "2.0",
      id: 1,
      protocol: "hermes-gateway-v1",
      result: { status: "ok", protocol: "hermes-gateway-v1", version: "0.2.0" },
    });
    await expect(healthPromise).resolves.toEqual({
      status: "ok",
      protocol: "hermes-gateway-v1",
      version: "0.2.0",
    });

    const steerPromise = client.steerTurn("sess-1", "focus on tests");
    const steerFrame = JSON.parse(ws?.sent[1] ?? "{}") as RpcRequest;
    expect(steerFrame).toEqual({
      jsonrpc: "2.0",
      id: 2,
      method: "turn.steer",
      params: { session_id: "sess-1", prompt: "focus on tests" },
    });
    ws?.emitServerJson({
      jsonrpc: "2.0",
      id: 2,
      result: { session_id: "sess-1", queued: true },
    });
    await expect(steerPromise).resolves.toEqual({ session_id: "sess-1", queued: true });

    const badPromise = client.request("unknown.method");
    ws?.emitServerJson({
      jsonrpc: "2.0",
      id: 3,
      error: { code: -32601, message: "Method not found" },
    });
    await expect(badPromise).rejects.toThrow(GatewayRpcError);

    client.disconnect();
  });

  it("falls back from /ws to /api/ws and delivers snake_case & PascalCase event notifications", async () => {
    const urls: string[] = [];
    const liveSockets: MockWebSocket[] = [];
    const events: GatewayEventNotification[] = [];

    const client = new HermesGatewayClient({
      baseUrl: "https://gateway.example.test",
      webSocketFactory: (url) => {
        urls.push(url);
        const ws = new MockWebSocket(url);
        if (url === "wss://gateway.example.test/ws") {
          queueMicrotask(() => ws.fail());
        } else {
          liveSockets.push(ws);
          queueMicrotask(() => ws.open());
        }
        return ws;
      },
    });

    client.onEvent((notification) => events.push(notification));
    await client.connect();

    expect(urls).toEqual(["wss://gateway.example.test/ws", "wss://gateway.example.test/api/ws"]);
    const liveSocket = liveSockets[0];
    expect(liveSocket).toBeDefined();

    liveSocket?.emitServerJson({
      jsonrpc: "2.0",
      method: "event",
      params: {
        session_id: "s-42",
        event: { type: "ReasoningDelta", delta: "Planning..." },
      },
    });
    liveSocket?.emitServerJson({
      jsonrpc: "2.0",
      method: "event",
      params: {
        session_id: "s-42",
        event: {
          type: "tool_started",
          call_id: "call-1",
          name: "terminal",
          summary: "cargo test",
        },
      },
    });
    liveSocket?.emitServerJson({
      jsonrpc: "2.0",
      method: "event",
      params: {
        session_id: "s-42",
        event: {
          type: "SubagentUpdated",
          child_id: "child-9",
          label: "verifier",
          state: "running",
        },
      },
    });

    expect(events).toEqual([
      { sessionId: "s-42", event: { type: "reasoning_delta", delta: "Planning..." } },
      {
        sessionId: "s-42",
        event: {
          type: "tool_started",
          call_id: "call-1",
          name: "terminal",
          summary: "cargo test",
        },
      },
      {
        sessionId: "s-42",
        event: {
          type: "subagent_updated",
          child_id: "child-9",
          label: "verifier",
          state: "running",
        },
      },
    ]);

    expect(
      normalizeAgentEvent({
        type: "ApprovalRequested",
        call_id: "a1",
        tool: "terminal",
        command_preview: "rm -rf /tmp/x",
        risk: "high",
        reason: "destructive",
      }),
    ).toEqual({
      type: "approval_requested",
      call_id: "a1",
      tool: "terminal",
      command_preview: "rm -rf /tmp/x",
      risk: "high",
      reason: "destructive",
    });

    client.disconnect();
  });

  it("streams SSE /v1/chat/completions with Authorization header and never leaks tokens in URLs", async () => {
    expect(buildWebSocketUrl("https://user:pass@hermes.local:8443/?token=bad#frag")).toBe(
      "wss://hermes.local:8443/ws",
    );

    const ssePayload = [
      'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}\n\n',
      'data: {"choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}\n\n',
      'data: {"choices":[{"delta":{"content":"Hermes!"},"finish_reason":"stop"}]}\n\n',
      "data: [DONE]\n\n",
    ].join("");

    const encoder = new TextEncoder();
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/healthz")) {
        expect((init?.headers as Record<string, string>)?.Authorization).toBe(
          "Bearer tok-header-only",
        );
        return new Response(
          JSON.stringify({ status: "ok", protocol: "hermes-gateway-v1", version: "0.2.0" }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      expect(url).toBe("http://127.0.0.1:8787/v1/chat/completions");
      expect((init?.headers as Record<string, string>)?.Authorization).toBe(
        "Bearer tok-header-only",
      );
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(encoder.encode(ssePayload));
          controller.close();
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    });

    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      bearerToken: "tok-header-only",
      fetchImpl: fetchMock,
    });

    const health = await client.getHealth();
    expect(health.health.status).toBe("ok");
    expect(health.latencyMs).toBeGreaterThanOrEqual(0);

    const chunks: string[] = [];
    const full = await client.streamChatCompletions(
      { model: "hermes", messages: [{ role: "user", content: "hi" }], stream: true },
      { onDelta: (delta) => chunks.push(delta) },
      { sessionId: "sess-sse" },
    );
    expect(chunks).toEqual(["Hello ", "Hermes!"]);
    expect(full).toBe("Hello Hermes!");
    expect(parseOpenAiSseData("[DONE]")).toEqual({ done: true });
  });
});
