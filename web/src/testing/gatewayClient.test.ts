import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
  buildWebSocketUrl,
  GatewayApiError,
  GatewayRpcError,
  HermesGatewayClient,
  normalizeAgentEvent,
  normalizeGatewayBaseUrl,
  parseOpenAiSseData,
  type WebSocketLike,
  writeSessionBearerToken,
} from "@/api/gatewayClient";
import {
  type GatewayEventNotification,
  type RpcRequest,
  GatewayApiError as TypesGatewayApiError,
} from "@/api/types";

class MockWebSocket implements WebSocketLike {
  readyState = 0;
  onopen: ((event: Event) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  readonly sent: string[] = [];
  readonly url: string;
  readonly closeCalls: Array<{ code?: number; reason?: string }> = [];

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

  close(code?: number, reason?: string): void {
    this.closeCalls.push({ code, reason });
    this.readyState = 3;
  }
}

describe("HermesGatewayClient", () => {
  it("authenticates via first-frame JSON-RPC auth, frames requests, and rejects structured RPC errors", async () => {
    const sockets: MockWebSocket[] = [];
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      bearerToken: "secret-test-token",
      webSocketFactory: (url) => {
        const ws = new MockWebSocket(url);
        sockets.push(ws);
        queueMicrotask(() => {
          ws.open();
          const authFrame = JSON.parse(ws.sent[0] ?? "{}") as RpcRequest;
          expect(authFrame).toEqual({
            jsonrpc: "2.0",
            id: 1,
            method: "auth",
            params: { token: "secret-test-token" },
          });
          ws.emitServerJson({
            jsonrpc: "2.0",
            id: authFrame.id,
            protocol: "hermes-gateway-v1",
            result: { authenticated: true },
          });
        });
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
    const healthFrame = JSON.parse(ws?.sent[1] ?? "{}") as RpcRequest;
    expect(healthFrame).toEqual({
      jsonrpc: "2.0",
      id: 2,
      method: "health",
      params: {},
    });
    ws?.emitServerJson({
      jsonrpc: "2.0",
      id: 2,
      protocol: "hermes-gateway-v1",
      result: { status: "ok", protocol: "hermes-gateway-v1", version: "0.2.0" },
    });
    await expect(healthPromise).resolves.toEqual({
      status: "ok",
      protocol: "hermes-gateway-v1",
      version: "0.2.0",
    });

    const steerPromise = client.steerTurn("sess-1", "focus on tests");
    const steerFrame = JSON.parse(ws?.sent[2] ?? "{}") as RpcRequest;
    expect(steerFrame).toEqual({
      jsonrpc: "2.0",
      id: 3,
      method: "turn.steer",
      params: { session_id: "sess-1", prompt: "focus on tests" },
    });
    ws?.emitServerJson({
      jsonrpc: "2.0",
      id: 3,
      result: { session_id: "sess-1", queued: true },
    });
    await expect(steerPromise).resolves.toEqual({ session_id: "sess-1", queued: true });

    const badPromise = client.request("unknown.method");
    ws?.emitServerJson({
      jsonrpc: "2.0",
      id: 4,
      error: { code: -32601, message: "Method not found" },
    });
    await expect(badPromise).rejects.toThrow(GatewayRpcError);

    client.disconnect();
  });

  it("rejects connect with -32001 when first-frame auth fails and picks up sessionStorage token", async () => {
    window.sessionStorage.clear();
    writeSessionBearerToken("bad-session-token", true);
    const sockets: MockWebSocket[] = [];

    try {
      const client = new HermesGatewayClient({
        baseUrl: "http://127.0.0.1:8787",
        webSocketFactory: (url) => {
          const ws = new MockWebSocket(url);
          sockets.push(ws);
          queueMicrotask(() => {
            ws.open();
            const first = JSON.parse(ws.sent[0] ?? "{}") as RpcRequest;
            expect(first.method).toBe("auth");
            expect(first.params).toEqual({ token: "bad-session-token" });
            ws.emitServerJson({
              jsonrpc: "2.0",
              id: first.id,
              error: { code: -32001, message: "Unauthorized" },
            });
            ws.readyState = 3;
            ws.onclose?.(new CloseEvent("close"));
          });
          return ws;
        },
      });

      await expect(client.connect()).rejects.toMatchObject({
        name: "GatewayRpcError",
        code: -32001,
        message: "Unauthorized",
      });
      // Must not retry fallback /api/ws after an explicit RPC auth rejection.
      expect(sockets).toHaveLength(1);
      expect(sockets[0]?.url).toBe("ws://127.0.0.1:8787/ws");
      expect(sockets[0]?.url).not.toContain("bad-session-token");
      expect(client.connectionState).toBe("error");
    } finally {
      window.sessionStorage.clear();
    }
  });

  it("ships CSP-clean index.html with zero inline scripts and an external theme-init.js", () => {
    const webRoot = path.resolve(import.meta.dirname, "../..");
    const indexHtml = fs.readFileSync(path.join(webRoot, "index.html"), "utf8");
    const scriptTags = [...indexHtml.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)];
    expect(scriptTags.length).toBeGreaterThanOrEqual(2);
    for (const match of scriptTags) {
      const attrs = match[1] ?? "";
      const body = (match[2] ?? "").trim();
      expect(attrs).toMatch(/\bsrc=["'][^"']+["']/i);
      expect(body).toBe("");
    }
    expect(indexHtml).toContain('<script src="/theme-init.js"></script>');

    const themeInitPath = path.join(webRoot, "public", "theme-init.js");
    expect(fs.existsSync(themeInitPath)).toBe(true);
    const themeInit = fs.readFileSync(themeInitPath, "utf8");
    expect(themeInit).toContain("madronis-ux-theme");
    expect(themeInit).toContain("dataset.uxTheme");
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
        expect((init?.headers as Record<string, string>)?.Authorization).toBeUndefined();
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

  it("includes session_id in approval.respond when provided and omits it when blank", async () => {
    let socket: MockWebSocket | undefined;
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      webSocketFactory: (url) => {
        const ws = new MockWebSocket(url);
        socket = ws;
        queueMicrotask(() => ws.open());
        return ws;
      },
    });
    await client.connect();

    const scoped = client.respondApproval("call-1", "approve_once", "sess-a");
    const scopedFrame = JSON.parse(socket?.sent[0] ?? "{}") as RpcRequest;
    expect(scopedFrame).toEqual({
      jsonrpc: "2.0",
      id: 1,
      method: "approval.respond",
      params: { approval_id: "call-1", choice: "approve_once", session_id: "sess-a" },
    });
    socket?.emitServerJson({
      jsonrpc: "2.0",
      id: 1,
      result: { approval_id: "call-1", accepted: true },
    });
    await expect(scoped).resolves.toEqual({ approval_id: "call-1", accepted: true });

    const unscoped = client.respondApproval("call-2", "deny", "   ");
    const unscopedFrame = JSON.parse(socket?.sent[1] ?? "{}") as RpcRequest;
    expect(unscopedFrame).toEqual({
      jsonrpc: "2.0",
      id: 2,
      method: "approval.respond",
      params: { approval_id: "call-2", choice: "deny" },
    });
    socket?.emitServerJson({
      jsonrpc: "2.0",
      id: 2,
      result: { approval_id: "call-2", accepted: false },
    });
    await expect(unscoped).resolves.toEqual({ approval_id: "call-2", accepted: false });

    client.disconnect();
  });

  it("rejects connect immediately on disconnect during handshake without opening fallback or setting error", async () => {
    const sockets: MockWebSocket[] = [];
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      webSocketFactory: (url) => {
        const ws = new MockWebSocket(url);
        sockets.push(ws);
        return ws;
      },
    });

    const connectPromise = client.connect();
    expect(sockets).toHaveLength(1);
    expect(client.connectionState).toBe("connecting");

    client.disconnect();
    await expect(connectPromise).rejects.toThrow("WebSocket disconnected");
    expect(sockets).toHaveLength(1);
    expect(sockets[0]?.closeCalls).toHaveLength(1);
    expect(client.connectionState).toBe("disconnected");
  });

  it("prevents a superseded connect attempt during auth from clobbering a newer connect", async () => {
    const sockets: MockWebSocket[] = [];
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      bearerToken: "tok-1",
      webSocketFactory: (url) => {
        const ws = new MockWebSocket(url);
        sockets.push(ws);
        return ws;
      },
    });

    const first = client.connect();
    const ws1 = sockets[0];
    expect(ws1).toBeDefined();
    ws1?.open();
    // ws1 is now awaiting its first-frame auth RPC response.
    expect(ws1?.sent).toHaveLength(1);

    const second = client.connect();
    expect(sockets).toHaveLength(2);
    const ws2 = sockets[1];
    expect(ws2?.url).toBe("ws://127.0.0.1:8787/ws");

    await expect(first).rejects.toThrow("WebSocket disconnected");
    // Must not have opened /api/ws fallback or flipped state to error.
    expect(sockets).toHaveLength(2);
    expect(client.connectionState).toBe("connecting");

    // Even if stale ws1 receives a late frame/close, ws2 stays authoritative.
    ws1?.emitServerJson({ jsonrpc: "2.0", id: 1, error: { code: -32001, message: "late" } });
    ws1?.fail();
    expect(client.connectionState).toBe("connecting");

    ws2?.open();
    const auth2 = JSON.parse(ws2?.sent[0] ?? "{}") as RpcRequest;
    ws2?.emitServerJson({ jsonrpc: "2.0", id: auth2.id, result: { authenticated: true } });
    await expect(second).resolves.toBeUndefined();
    expect(client.connectionState).toBe("connected");
    expect(sockets).toHaveLength(2);

    client.disconnect();
  });

  it("times out stalled WebSocket handshakes and closes the socket", async () => {
    vi.useFakeTimers();
    try {
      const sockets: MockWebSocket[] = [];
      const client = new HermesGatewayClient({
        baseUrl: "http://127.0.0.1:8787",
        fallbackWsPath: null,
        connectTimeoutMs: 250,
        webSocketFactory: (url) => {
          const ws = new MockWebSocket(url);
          sockets.push(ws);
          return ws;
        },
      });

      const connectPromise = client.connect();
      const expectation = expect(connectPromise).rejects.toThrow(/handshake timed out/i);
      await vi.advanceTimersByTimeAsync(250);
      await expectation;
      expect(sockets).toHaveLength(1);
      expect(sockets[0]?.closeCalls).toEqual([{ code: 4000, reason: "handshake timeout" }]);
      expect(client.connectionState).toBe("error");
    } finally {
      vi.useRealTimers();
    }
  });

  it("rejects cleartext non-loopback http:// URLs unless allowInsecureHttp is enabled", async () => {
    expect(normalizeGatewayBaseUrl("http://localhost:8787/")).toBe("http://localhost:8787");
    expect(normalizeGatewayBaseUrl("http://127.0.0.1:8787/")).toBe("http://127.0.0.1:8787");
    expect(normalizeGatewayBaseUrl("http://127.0.0.2:8787")).toBe("http://127.0.0.2:8787");
    expect(normalizeGatewayBaseUrl("http://[::1]:8787/")).toBe("http://[::1]:8787");
    expect(normalizeGatewayBaseUrl("https://gateway.example.test:8443/")).toBe(
      "https://gateway.example.test:8443",
    );

    for (const bad of [
      "http://gateway.example.test:8787",
      "http://10.0.0.5:8787",
      "http://0.0.0.0:8787",
      "http://localhost.evil.test:8787",
    ]) {
      expect(() => normalizeGatewayBaseUrl(bad)).toThrow(/loopback/i);
      expect(() => buildWebSocketUrl(bad)).toThrow(/loopback/i);
    }

    expect(normalizeGatewayBaseUrl("http://10.0.0.5:8787/", { allowInsecureHttp: true })).toBe(
      "http://10.0.0.5:8787",
    );

    const urls: string[] = [];
    const client = new HermesGatewayClient({
      baseUrl: "http://10.0.0.5:8787",
      allowInsecureHttp: true,
      webSocketFactory: (url) => {
        urls.push(url);
        const ws = new MockWebSocket(url);
        queueMicrotask(() => ws.open());
        return ws;
      },
    });
    await client.connect();
    expect(urls).toEqual(["ws://10.0.0.5:8787/ws"]);
    expect(() => client.configure({ allowInsecureHttp: false })).toThrow(/loopback/i);
    expect(client.baseUrl).toBe("http://10.0.0.5:8787");
    client.disconnect();
  });

  it("cancels and unlocks SSE readers on early [DONE], truncated EOF, and trailing error frames", async () => {
    const encoder = new TextEncoder();

    // 1. Early [DONE] while stream remains open must cancel and unlock reader.
    let cancelledEarly = false;
    const openStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":null}]}\n\ndata: [DONE]\n\n',
          ),
        );
      },
      cancel() {
        cancelledEarly = true;
      },
    });
    const earlyClient = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: async () =>
        new Response(openStream, { status: 200, headers: { "Content-Type": "text/event-stream" } }),
    });
    const earlyText = await earlyClient.streamChatCompletions(
      { model: "hermes", messages: [{ role: "user", content: "hi" }], stream: true },
      { onDelta: () => {} },
    );
    expect(earlyText).toBe("ok");
    expect(cancelledEarly).toBe(true);
    expect(openStream.locked).toBe(false);

    // 2. Truncated EOF without [DONE] or finish_reason must throw and unlock reader.
    const truncatedStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode('data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'),
        );
        controller.close();
      },
    });
    const truncatedErrors: string[] = [];
    const truncatedClient = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: async () =>
        new Response(truncatedStream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        }),
    });
    await expect(
      truncatedClient.streamChatCompletions(
        { model: "hermes", messages: [{ role: "user", content: "hi" }], stream: true },
        { onDelta: () => {}, onError: (msg) => truncatedErrors.push(msg) },
      ),
    ).rejects.toThrow(/unexpectedly|completion/i);
    expect(truncatedErrors).toHaveLength(1);
    expect(truncatedStream.locked).toBe(false);

    // 3. Trailing error frame without newline must be flushed, thrown, and unlock reader.
    const errStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('data: {"error":{"message":"backend boom"}}'));
        controller.close();
      },
    });
    const trailingErrors: string[] = [];
    const errClient = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: async () =>
        new Response(errStream, { status: 200, headers: { "Content-Type": "text/event-stream" } }),
    });
    await expect(
      errClient.streamChatCompletions(
        { model: "hermes", messages: [{ role: "user", content: "hi" }], stream: true },
        { onDelta: () => {}, onError: (msg) => trailingErrors.push(msg) },
      ),
    ).rejects.toThrow("backend boom");
    expect(trailingErrors).toEqual(["backend boom"]);
    expect(errStream.locked).toBe(false);

    // 4. Split UTF-8 chunk with trailing finish_reason frame and no trailing newline succeeds.
    const bytes = encoder.encode(
      'data: {"choices":[{"delta":{"content":"café"},"finish_reason":"stop"}]}',
    );
    const splitAt = bytes.indexOf(0xc3) + 1;
    const utf8Stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(bytes.slice(0, splitAt));
        controller.enqueue(bytes.slice(splitAt));
        controller.close();
      },
    });
    const finishReasons: Array<string | null> = [];
    const utf8Client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: async () =>
        new Response(utf8Stream, { status: 200, headers: { "Content-Type": "text/event-stream" } }),
    });
    const utf8Text = await utf8Client.streamChatCompletions(
      { model: "hermes", messages: [{ role: "user", content: "hi" }], stream: true },
      { onDelta: () => {}, onFinish: (reason) => finishReasons.push(reason) },
    );
    expect(utf8Text).toBe("café");
    expect(finishReasons).toEqual(["stop"]);
    expect(utf8Stream.locked).toBe(false);
  });

  it("calls dashboard REST endpoints with exact paths, URL-encoding, JSON content-type, bearer auth, and AbortSignal", async () => {
    expect(GatewayApiError).toBe(TypesGatewayApiError);
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const fetchImpl: typeof fetch = async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      calls.push({ url, init });
      const parsed = new URL(url);
      const method = init?.method ?? "GET";

      if (method === "GET" && parsed.pathname === "/api/status") {
        return new Response(
          JSON.stringify({ status: "ok", version: "0.2.0", session_count: 3, job_count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (method === "POST" && parsed.pathname.endsWith("/fork")) {
        return new Response(
          JSON.stringify({
            session: {
              id: "sess-forked",
              title: "Forked Copy",
              platform: "ws",
              provider: "gateway",
              model: "hermes",
              cwd: "/",
              usage: { input_tokens: 0, output_tokens: 0 },
              message_count: 1,
              created_at: "2026-12-17T00:00:00Z",
              updated_at: "2026-12-17T00:00:00Z",
            },
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        );
      }
      if (method === "DELETE") {
        return new Response(null, { status: 204 });
      }
      if (method === "POST" && parsed.pathname === "/api/jobs") {
        return new Response(
          JSON.stringify({
            job: {
              id: "job-1",
              name: "Audit",
              schedule: "0 2 * * *",
              prompt: "Check health",
              platform: "cli",
              enabled: true,
              created_at: "2026-12-17T00:00:00Z",
            },
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        );
      }
      if (method === "POST" && parsed.pathname.endsWith("/pause")) {
        return new Response(JSON.stringify({ id: "job/a?b=1", enabled: false }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (method === "POST" && parsed.pathname.endsWith("/resume")) {
        return new Response(JSON.stringify({ id: "job/a?b=1", enabled: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (method === "GET" && parsed.pathname.endsWith("/runs")) {
        return new Response(
          JSON.stringify({
            runs: [
              {
                id: 7,
                job_id: "job/a?b=1",
                started_at: "2026-12-17T01:00:00Z",
                finished_at: "2026-12-17T01:00:02Z",
                status: "success",
                summary: "All checks passed",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (method === "GET" && parsed.pathname === "/api/memory") {
        return new Response(
          JSON.stringify({
            memories: [
              {
                id: "m-1",
                scope: "agent",
                key: "deploy/region",
                content: "eu-west-2",
                tags: ["ops"],
                updated_at: "2026-12-17T01:00:00Z",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (method === "PUT" && parsed.pathname === "/api/memory") {
        return new Response(
          JSON.stringify({
            memory: {
              id: "m-2",
              scope: "user",
              key: "pref/tz",
              content: "UTC",
              tags: ["tz"],
              updated_at: "2026-12-17T01:05:00Z",
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (method === "GET" && parsed.pathname === "/api/pairing") {
        return new Response(JSON.stringify({ tracked_senders: 4, locked: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(null, { status: 404 });
    };

    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787/",
      bearerToken: "rest-secret-token",
      fetchImpl,
    });
    const controller = new AbortController();
    const headerOf = (index: number, name: string): string | undefined =>
      (calls[index]?.init?.headers as Record<string, string> | undefined)?.[name];

    expect(await client.getStatus(controller.signal)).toEqual({
      status: "ok",
      version: "0.2.0",
      session_count: 3,
      job_count: 2,
    });
    expect(calls[0]?.url).toBe("http://127.0.0.1:8787/api/status");
    expect(calls[0]?.init?.signal).toBe(controller.signal);
    expect(headerOf(0, "Authorization")).toBe("Bearer rest-secret-token");

    const forked = await client.forkSession("sess/1?x=2", { title: "Forked Copy" });
    expect(forked.id).toBe("sess-forked");
    expect(calls[1]?.url).toBe("http://127.0.0.1:8787/api/sessions/sess%2F1%3Fx%3D2/fork");
    expect(headerOf(1, "Content-Type")).toBe("application/json");
    expect(calls[1]?.init?.body).toBe(JSON.stringify({ title: "Forked Copy" }));

    await client.deleteSession("sess/1#frag");
    expect(calls[2]?.url).toBe("http://127.0.0.1:8787/api/sessions/sess%2F1%23frag");
    expect(calls[2]?.init?.method).toBe("DELETE");

    const createdJob = await client.createJob({
      name: "Audit",
      schedule: "0 2 * * *",
      prompt: "Check health",
    });
    expect(createdJob.id).toBe("job-1");
    expect(calls[3]?.url).toBe("http://127.0.0.1:8787/api/jobs");
    expect(headerOf(3, "Content-Type")).toBe("application/json");

    expect(await client.pauseJob("job/a?b=1")).toEqual({ id: "job/a?b=1", enabled: false });
    expect(calls[4]?.url).toBe("http://127.0.0.1:8787/api/jobs/job%2Fa%3Fb%3D1/pause");
    expect(headerOf(4, "Content-Type")).toBe("application/json");

    expect(await client.resumeJob("job/a?b=1")).toEqual({ id: "job/a?b=1", enabled: true });
    expect(calls[5]?.url).toBe("http://127.0.0.1:8787/api/jobs/job%2Fa%3Fb%3D1/resume");
    expect(headerOf(5, "Content-Type")).toBe("application/json");

    const runs = await client.getJobRuns("job/a?b=1", 10);
    expect(runs).toHaveLength(1);
    expect(runs[0]?.summary).toBe("All checks passed");
    expect(calls[6]?.url).toBe("http://127.0.0.1:8787/api/jobs/job%2Fa%3Fb%3D1/runs?limit=10");

    await client.deleteJob("job/a?b=1");
    expect(calls[7]?.url).toBe("http://127.0.0.1:8787/api/jobs/job%2Fa%3Fb%3D1");

    const memories = await client.listMemory("agent", 25);
    expect(memories[0]?.content).toBe("eu-west-2");
    expect(calls[8]?.url).toBe("http://127.0.0.1:8787/api/memory?scope=agent&limit=25");

    const saved = await client.upsertMemory({
      scope: "user",
      key: "pref/tz",
      content: "UTC",
      tags: ["tz"],
    });
    expect(saved.id).toBe("m-2");
    expect(calls[9]?.url).toBe("http://127.0.0.1:8787/api/memory");
    expect(calls[9]?.init?.method).toBe("PUT");
    expect(headerOf(9, "Content-Type")).toBe("application/json");

    await client.deleteMemory("user", "pref/tz key?x");
    expect(calls[10]?.url).toBe("http://127.0.0.1:8787/api/memory/user/pref%2Ftz%20key%3Fx");

    expect(await client.getPairingStatus()).toEqual({ tracked_senders: 4, locked: true });
    expect(calls[11]?.url).toBe("http://127.0.0.1:8787/api/pairing");
  });

  it("maps 409 Conflict to GatewayApiError with narrow isManagedLocked, bounds error bodies, and redacts raw and encoded bearer tokens", async () => {
    const token = "super+secret/bearer=xyz";
    const encodedToken = encodeURIComponent(token);
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      bearerToken: token,
      fetchImpl: async (input) => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.endsWith("/pause")) {
          return new Response(
            JSON.stringify({ error: { message: "installation is managed; write refused" } }),
            { status: 409, headers: { "Content-Type": "application/json" } },
          );
        }
        if (url.endsWith("/fork")) {
          return new Response(JSON.stringify({ error: { message: "Conflict" } }), {
            status: 409,
            headers: { "Content-Type": "application/json" },
          });
        }
        if (url.endsWith("/resume")) {
          return new Response(
            JSON.stringify({ error: { message: `leaked ${token} and ${encodedToken} in error` } }),
            { status: 500, headers: { "Content-Type": "application/json" } },
          );
        }
        if (url.endsWith("/api/status")) {
          return new Response("x".repeat(64 * 1024), { status: 502 });
        }
        return new Response(JSON.stringify({ unexpected: true }), { status: 200 });
      },
    });

    await expect(client.pauseJob("j1")).rejects.toMatchObject({
      name: "GatewayApiError",
      status: 409,
      isManagedLocked: true,
      message: "installation is managed; write refused",
    });

    await expect(client.forkSession("s1")).rejects.toMatchObject({
      name: "GatewayApiError",
      status: 409,
      isManagedLocked: false,
      message: "Conflict",
    });

    expect(new GatewayApiError(409, "unable to verify managed lock state").isManagedLocked).toBe(
      true,
    );
    expect(
      new GatewayApiError(409, "environment key is pinned; write refused").isManagedLocked,
    ).toBe(true);
    expect(new GatewayApiError(409, "wrapped lock text", false).isManagedLocked).toBe(false);

    try {
      await client.resumeJob("j1");
      expect.unreachable("expected 500 error");
    } catch (error) {
      expect(error).toBeInstanceOf(GatewayApiError);
      const apiErr = error as GatewayApiError;
      expect(apiErr.status).toBe(500);
      expect(apiErr.isManagedLocked).toBe(false);
      expect(apiErr.message).not.toContain(token);
      expect(apiErr.message).not.toContain(encodedToken);
      expect(apiErr.message).toContain("[REDACTED]");
    }

    await expect(client.getStatus()).rejects.toMatchObject({
      status: 502,
      isManagedLocked: false,
      message: "Gateway request failed (502)",
    });

    await expect(client.getPairingStatus()).rejects.toBeInstanceOf(GatewayApiError);
  });

  it("rejects empty, dot, and control-character REST path segments before calling fetch", async () => {
    const fetchSpy = vi.fn<typeof fetch>();
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: fetchSpy,
    });

    for (const bad of ["", "   ", ".", "..", "a\u0000b", "a\nb", "a\u007fb", "a\u0085b"]) {
      await expect(client.forkSession(bad)).rejects.toThrow(/Invalid session id/);
      await expect(client.deleteSession(bad)).rejects.toThrow(/Invalid session id/);
      await expect(client.compactSession(bad)).rejects.toThrow(/Invalid session id/);
      await expect(client.undoSession(bad)).rejects.toThrow(/Invalid session id/);
      await expect(client.deleteJob(bad)).rejects.toThrow(/Invalid job id/);
      await expect(client.pauseJob(bad)).rejects.toThrow(/Invalid job id/);
      await expect(client.resumeJob(bad)).rejects.toThrow(/Invalid job id/);
      await expect(client.runJob(bad)).rejects.toThrow(/Invalid job id/);
      await expect(client.getJobRuns(bad)).rejects.toThrow(/Invalid job id/);
      await expect(client.deleteMemory("agent", bad)).rejects.toThrow(/Invalid memory key/);
    }
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("calls runJob, getConfig, and searchMemory with exact contracts, validates queries, and maps 409/429/503", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const sampleConfig = {
      bind: "127.0.0.1",
      port: 8787,
      enable_openai_api: true,
      allow_from_count: 2,
      allow_admin_from_count: 1,
      whatsapp_configured: false,
      msgraph_configured: true,
      memory_enabled: true,
      memory_max_entries: 500,
      cron_max_concurrency: 4,
      cron_job_timeout_secs: 120,
      managed_locked: true,
    };

    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      bearerToken: "cfg-secret",
      fetchImpl: async (input, init) => {
        const url = typeof input === "string" ? input : input.toString();
        calls.push({ url, init });
        const parsed = new URL(url);
        if (init?.method === "POST" && parsed.pathname === "/api/jobs/job%2F1/run") {
          return new Response(
            JSON.stringify({
              run: {
                id: 42,
                job_id: "job/1",
                started_at: "2026-12-17T02:00:00Z",
                finished_at: "2026-12-17T02:00:03Z",
                status: "success",
                summary: "Manual run succeeded",
              },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (init?.method === "POST" && parsed.pathname === "/api/jobs/busy/run") {
          return new Response(JSON.stringify({ error: { message: "Conflict" } }), {
            status: 409,
            headers: { "Content-Type": "application/json" },
          });
        }
        if (init?.method === "POST" && parsed.pathname === "/api/jobs/limited/run") {
          return new Response(
            JSON.stringify({ error: { message: "Too many concurrent requests" } }),
            { status: 429, headers: { "Content-Type": "application/json" } },
          );
        }
        if (init?.method === "POST" && parsed.pathname === "/api/jobs/down/run") {
          return new Response(
            JSON.stringify({ error: { message: "Cron scheduler executor is unavailable" } }),
            { status: 503, headers: { "Content-Type": "application/json" } },
          );
        }
        if (parsed.pathname === "/api/config") {
          return new Response(JSON.stringify(sampleConfig), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        if (parsed.pathname === "/api/memory/search") {
          return new Response(
            JSON.stringify({
              entries: [
                {
                  id: "m-9",
                  scope: "agent",
                  key: "deploy.region",
                  content: "eu-west-2",
                  tags: ["ops"],
                  updated_at: "2026-12-17T02:00:00Z",
                },
              ],
              count: 1,
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response(null, { status: 404 });
      },
    });

    const controller = new AbortController();
    const run = await client.runJob("job/1", controller.signal);
    expect(run).toEqual({
      id: 42,
      job_id: "job/1",
      started_at: "2026-12-17T02:00:00Z",
      finished_at: "2026-12-17T02:00:03Z",
      status: "success",
      summary: "Manual run succeeded",
    });
    expect(calls[0]?.url).toBe("http://127.0.0.1:8787/api/jobs/job%2F1/run");
    expect(calls[0]?.init?.signal).toBe(controller.signal);
    expect((calls[0]?.init?.headers as Record<string, string> | undefined)?.["Content-Type"]).toBe(
      "application/json",
    );
    expect((calls[0]?.init?.headers as Record<string, string> | undefined)?.Authorization).toBe(
      "Bearer cfg-secret",
    );

    expect(await client.getConfig()).toEqual(sampleConfig);
    expect(calls[1]?.url).toBe("http://127.0.0.1:8787/api/config");

    const search = await client.searchMemory("eu west & ops", "agent", 15);
    expect(search.count).toBe(1);
    expect(search.entries[0]?.key).toBe("deploy.region");
    expect(calls[2]?.url).toBe(
      "http://127.0.0.1:8787/api/memory/search?q=eu+west+%26+ops&scope=agent&limit=15",
    );

    await expect(client.runJob("busy")).rejects.toMatchObject({
      status: 409,
      isManagedLocked: false,
      message: "Conflict",
    });
    await expect(client.runJob("limited")).rejects.toMatchObject({
      status: 429,
      isManagedLocked: false,
    });
    await expect(client.runJob("down")).rejects.toMatchObject({
      status: 503,
      isManagedLocked: false,
    });

    const callsBeforeInvalid = calls.length;
    for (const badQuery of [
      "",
      "   ",
      "a".repeat(257),
      "é".repeat(129),
      "hello\u0000world",
      "line\nbreak",
      "del\u007fchar",
      "c1\u009fchar",
    ]) {
      await expect(client.searchMemory(badQuery)).rejects.toThrow(/Invalid search query/);
    }
    expect(calls).toHaveLength(callsBeforeInvalid);

    // Reject fractional, negative, or unsafe integer protocol fields
    const badIntClient = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: async (input) => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.endsWith("/run")) {
          return new Response(
            JSON.stringify({
              run: {
                id: 1.5,
                job_id: "j",
                started_at: "2026-12-17T00:00:00Z",
                status: "success",
                summary: "",
              },
            }),
            { status: 200 },
          );
        }
        if (url.includes("/memory/search")) {
          return new Response(JSON.stringify({ entries: [], count: -1 }), { status: 200 });
        }
        return new Response(JSON.stringify({ ...sampleConfig, port: 8787.2 }), { status: 200 });
      },
    });
    await expect(badIntClient.runJob("j")).rejects.toBeInstanceOf(GatewayApiError);
    await expect(badIntClient.searchMemory("x")).rejects.toBeInstanceOf(GatewayApiError);
    await expect(badIntClient.getConfig()).rejects.toBeInstanceOf(GatewayApiError);
  });

  it("calls listToolsets and setSessionModel with strict validation, traversal guards, and error redaction", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const secret = "tok-super/secret=99";
    const sampleToolsets = {
      toolsets: [
        { name: "core", tool_count: 2, tools: ["read_file", "search"] },
        { name: "hidden", tool_count: 1, tools: [] },
      ],
      count: 2,
      total_tools: 3,
    };

    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      bearerToken: secret,
      fetchImpl: async (input, init) => {
        const url = typeof input === "string" ? input : input.toString();
        calls.push({ url, init });
        const parsed = new URL(url);
        if (init?.method === "GET" && parsed.pathname === "/v1/toolsets") {
          return new Response(JSON.stringify(sampleToolsets), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        if (init?.method === "POST" && parsed.pathname === "/api/sessions/sess%2F1/model") {
          const body = JSON.parse(String(init.body)) as { model: string };
          return new Response(
            JSON.stringify({
              session_id: "sess/1",
              model: body.model,
              scope: "agent",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (init?.method === "POST" && parsed.pathname === "/api/sessions/locked/model") {
          return new Response(
            JSON.stringify({
              error: {
                message: `Installation is managed; token ${secret} and ${encodeURIComponent(secret)} refused`,
              },
            }),
            { status: 409, headers: { "Content-Type": "application/json" } },
          );
        }
        if (init?.method === "POST" && parsed.pathname === "/api/sessions/missing/model") {
          return new Response(JSON.stringify({ error: { message: "Session not found" } }), {
            status: 404,
            headers: { "Content-Type": "application/json" },
          });
        }
        if (init?.method === "POST" && parsed.pathname === "/api/sessions/conflict/model") {
          return new Response(JSON.stringify({ error: { message: "Conflict" } }), {
            status: 409,
            headers: { "Content-Type": "application/json" },
          });
        }
        return new Response(null, { status: 404 });
      },
    });

    const controller = new AbortController();
    expect(await client.listToolsets(controller.signal)).toEqual(sampleToolsets);
    expect(calls[0]?.url).toBe("http://127.0.0.1:8787/v1/toolsets");
    expect(calls[0]?.init?.signal).toBe(controller.signal);

    const switched = await client.setSessionModel(
      "sess/1",
      "  claude-sonnet-4  ",
      controller.signal,
    );
    expect(switched).toEqual({
      session_id: "sess/1",
      model: "claude-sonnet-4",
      scope: "agent",
    });
    expect(calls[1]?.url).toBe("http://127.0.0.1:8787/api/sessions/sess%2F1/model");
    expect(calls[1]?.init?.body).toBe(JSON.stringify({ model: "claude-sonnet-4" }));
    expect((calls[1]?.init?.headers as Record<string, string> | undefined)?.["Content-Type"]).toBe(
      "application/json",
    );

    // 409 managed lock redacts raw & URL-encoded bearer token
    try {
      await client.setSessionModel("locked", "gpt-4o");
      expect.unreachable("expected GatewayApiError");
    } catch (err) {
      expect(err).toBeInstanceOf(GatewayApiError);
      const apiErr = err as GatewayApiError;
      expect(apiErr.status).toBe(409);
      expect(apiErr.isManagedLocked).toBe(true);
      expect(apiErr.message).not.toContain(secret);
      expect(apiErr.message).not.toContain(encodeURIComponent(secret));
      expect(apiErr.message).toContain("[REDACTED]");
    }

    await expect(client.setSessionModel("missing", "gpt-4o")).rejects.toMatchObject({
      status: 404,
      isManagedLocked: false,
      message: "Session not found",
    });
    await expect(client.setSessionModel("conflict", "gpt-4o")).rejects.toMatchObject({
      status: 409,
      isManagedLocked: false,
      message: "Conflict",
    });

    // Traversal and invalid session IDs rejected without sending a request
    const callsBeforeInvalid = calls.length;
    for (const badId of ["", "   ", ".", "..", "sess\u0000x"]) {
      await expect(client.setSessionModel(badId, "gpt-4o")).rejects.toThrow(/Invalid session id/);
    }
    // Invalid model names rejected without sending a request
    for (const badModel of [
      "",
      "   ",
      "a".repeat(129),
      "é".repeat(65),
      "gpt 4o",
      "gpt\t4o",
      "gpt-4o\n",
      "gpt\u00004o",
      "gpt\u007f4o",
      "gpt\u009f4o",
      "gpt\u200b4o",
      "gpt\u{e0001}4o",
    ]) {
      await expect(client.setSessionModel("sess-1", badModel)).rejects.toThrow(
        /Invalid model name/,
      );
    }
    expect(calls).toHaveLength(callsBeforeInvalid);

    // Malformed listToolsets payloads rejected with non-secret GatewayApiError
    const malformedToolsets: unknown[] = [
      null,
      [],
      { toolsets: "nope", count: 0, total_tools: 0 },
      { toolsets: [], count: -1, total_tools: 0 },
      { toolsets: [], count: 0.5, total_tools: 0 },
      { toolsets: [], count: 0, total_tools: Number.MAX_SAFE_INTEGER + 1 },
      { toolsets: [], count: 1, total_tools: 0 },
      { toolsets: [{ name: "a", tool_count: 0, tools: [] }], count: 0, total_tools: 0 },
      { toolsets: [{ name: 42, tool_count: 0, tools: [] }], count: 1, total_tools: 0 },
      { toolsets: [{ name: "", tool_count: 0, tools: [] }], count: 1, total_tools: 0 },
      { toolsets: [{ name: "   ", tool_count: 0, tools: [] }], count: 1, total_tools: 0 },
      { toolsets: [{ name: "a", tool_count: -1, tools: [] }], count: 1, total_tools: 0 },
      { toolsets: [{ name: "a", tool_count: 1, tools: ["x", "y"] }], count: 1, total_tools: 1 },
      { toolsets: [{ name: "a", tool_count: 1, tools: [123] }], count: 1, total_tools: 1 },
    ];
    for (const payload of malformedToolsets) {
      const badClient = new HermesGatewayClient({
        baseUrl: "http://127.0.0.1:8787",
        bearerToken: secret,
        fetchImpl: async () => new Response(JSON.stringify(payload), { status: 200 }),
      });
      await expect(badClient.listToolsets()).rejects.toMatchObject({
        status: 200,
        message: "Invalid toolsets response",
      });
    }

    // Malformed setSessionModel payloads rejected
    for (const payload of [
      {},
      { session_id: "", model: "m", scope: "agent" },
      { session_id: "   ", model: "m", scope: "agent" },
      { session_id: "other", model: "m", scope: "agent" },
      { session_id: "s", model: "", scope: "agent" },
      { session_id: "s", model: "   ", scope: "agent" },
      { session_id: "s", model: "m", scope: "" },
      { session_id: "s", model: "m", scope: "   " },
      { session_id: "s", model: 1, scope: "agent" },
    ]) {
      const badClient = new HermesGatewayClient({
        baseUrl: "http://127.0.0.1:8787",
        fetchImpl: async () => new Response(JSON.stringify(payload), { status: 200 }),
      });
      await expect(badClient.setSessionModel("s", "m")).rejects.toMatchObject({
        status: 200,
        message: "Invalid set session model response",
      });
    }
  });

  it("calls listSkills with strict validation and 401 bearer-token redaction", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const secret = "tok-skills/secret=77";
    const sampleSkills = {
      skills: [
        { name: "arxiv-search", description: "Search research preprints", category: "research" },
        { name: "scratchpad", description: "", category: null },
      ],
      count: 2,
    };

    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      bearerToken: secret,
      fetchImpl: async (input, init) => {
        const url = typeof input === "string" ? input : input.toString();
        calls.push({ url, init });
        return new Response(JSON.stringify(sampleSkills), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      },
    });

    const controller = new AbortController();
    expect(await client.listSkills(controller.signal)).toEqual(sampleSkills);
    expect(calls).toHaveLength(1);
    expect(calls[0]?.url).toBe("http://127.0.0.1:8787/v1/skills");
    expect(calls[0]?.init?.method).toBe("GET");
    expect(calls[0]?.init?.signal).toBe(controller.signal);
    expect((calls[0]?.init?.headers as Record<string, string> | undefined)?.Authorization).toBe(
      `Bearer ${secret}`,
    );

    // 401 unauthorized redacts raw & URL-encoded bearer token
    const unauthClient = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      bearerToken: secret,
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            error: {
              message: `Unauthorized: rejected ${secret} (${encodeURIComponent(secret)})`,
            },
          }),
          { status: 401, headers: { "Content-Type": "application/json" } },
        ),
    });
    try {
      await unauthClient.listSkills();
      expect.unreachable("expected GatewayApiError");
    } catch (err) {
      expect(err).toBeInstanceOf(GatewayApiError);
      const apiErr = err as GatewayApiError;
      expect(apiErr.status).toBe(401);
      expect(apiErr.message).not.toContain(secret);
      expect(apiErr.message).not.toContain(encodeURIComponent(secret));
      expect(apiErr.message).toContain("[REDACTED]");
    }

    // Malformed payloads rejected with non-secret GatewayApiError
    const malformedPayloads: unknown[] = [
      null,
      [],
      { skills: "nope", count: 0 },
      { skills: [], count: -1 },
      { skills: [], count: 0.5 },
      { skills: [], count: Number.MAX_SAFE_INTEGER + 1 },
      { skills: [], count: 1 },
      { skills: [{ name: "a", description: "", category: null }], count: 0 },
      { skills: [null], count: 1 },
      { skills: [{ name: 42, description: "", category: null }], count: 1 },
      { skills: [{ name: "", description: "", category: null }], count: 1 },
      { skills: [{ name: "   ", description: "", category: null }], count: 1 },
      { skills: [{ name: "a", description: 123, category: null }], count: 1 },
      { skills: [{ name: "a", description: "" }], count: 1 },
      { skills: [{ name: "a", description: "", category: 99 }], count: 1 },
      { skills: [{ name: "a", description: "", category: true }], count: 1 },
      { skills: [{ name: "a", description: "", category: [] }], count: 1 },
    ];
    for (const payload of malformedPayloads) {
      const badClient = new HermesGatewayClient({
        baseUrl: "http://127.0.0.1:8787",
        bearerToken: secret,
        fetchImpl: async () => new Response(JSON.stringify(payload), { status: 200 }),
      });
      await expect(badClient.listSkills()).rejects.toMatchObject({
        status: 200,
        message: "Invalid skills response",
      });
    }
  });

  it("calls compactSession and undoSession with exact contracts, validates payloads, distinguishes 409 lock vs busy, and redacts tokens", async () => {
    const secret = "compact+undo/secret=tok!";
    const sessionId = "sess/a+b";
    const encoded = encodeURIComponent(sessionId);
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const responses: Response[] = [
      new Response(
        JSON.stringify({
          session_id: sessionId,
          compressed: true,
          before_messages: 24,
          after_messages: 8,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
      new Response(
        JSON.stringify({
          session_id: sessionId,
          compressed: false,
          before_messages: 4,
          after_messages: 4,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
      new Response(JSON.stringify({ session_id: sessionId, restored: true, turn: 3 }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
      new Response(JSON.stringify({ session_id: sessionId, restored: false, turn: null }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    ];

    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787/",
      bearerToken: secret,
      fetchImpl: async (input, init) => {
        calls.push({ url: typeof input === "string" ? input : input.toString(), init });
        const next = responses.shift();
        if (!next) {
          throw new Error("unexpected fetch");
        }
        return next;
      },
    });

    const controller = new AbortController();
    expect(await client.compactSession(sessionId, controller.signal)).toEqual({
      session_id: sessionId,
      compressed: true,
      before_messages: 24,
      after_messages: 8,
    });
    expect(await client.compactSession(sessionId)).toEqual({
      session_id: sessionId,
      compressed: false,
      before_messages: 4,
      after_messages: 4,
    });
    expect(await client.undoSession(sessionId, controller.signal)).toEqual({
      session_id: sessionId,
      restored: true,
      turn: 3,
    });
    expect(await client.undoSession(sessionId)).toEqual({
      session_id: sessionId,
      restored: false,
      turn: null,
    });

    expect(calls[0]?.url).toBe(`http://127.0.0.1:8787/api/sessions/${encoded}/compact`);
    expect(calls[0]?.init?.method).toBe("POST");
    expect(calls[0]?.init?.body).toBe("{}");
    expect(calls[0]?.init?.signal).toBe(controller.signal);
    const compactHeaders = calls[0]?.init?.headers as Record<string, string> | undefined;
    expect(compactHeaders?.Authorization).toBe(`Bearer ${secret}`);
    expect(compactHeaders?.["Content-Type"]).toBe("application/json");
    expect(compactHeaders?.Accept).toBe("application/json");

    expect(calls[2]?.url).toBe(`http://127.0.0.1:8787/api/sessions/${encoded}/undo`);
    expect(calls[2]?.init?.method).toBe("POST");
    expect(calls[2]?.init?.body).toBe("{}");
    expect(calls[2]?.init?.signal).toBe(controller.signal);
    const undoHeaders = calls[2]?.init?.headers as Record<string, string> | undefined;
    expect(undoHeaders?.Authorization).toBe(`Bearer ${secret}`);
    expect(undoHeaders?.["Content-Type"]).toBe("application/json");

    const malformedCompact: unknown[] = [
      null,
      [],
      { session_id: "", compressed: true, before_messages: 2, after_messages: 1 },
      { session_id: "other", compressed: true, before_messages: 2, after_messages: 1 },
      { session_id: "s1", compressed: "yes", before_messages: 2, after_messages: 1 },
      { session_id: "s1", compressed: true, before_messages: -1, after_messages: 1 },
      { session_id: "s1", compressed: true, before_messages: 2.5, after_messages: 1 },
      {
        session_id: "s1",
        compressed: true,
        before_messages: Number.MAX_SAFE_INTEGER + 1,
        after_messages: 1,
      },
      { session_id: "s1", compressed: true, before_messages: 2 },
      { session_id: "s1", compressed: true, before_messages: 2, after_messages: -1 },
      { session_id: "s1", compressed: true, before_messages: 2, after_messages: 1.5 },
    ];
    for (const payload of malformedCompact) {
      const badClient = new HermesGatewayClient({
        baseUrl: "http://127.0.0.1:8787",
        fetchImpl: async () => new Response(JSON.stringify(payload), { status: 200 }),
      });
      await expect(badClient.compactSession("s1")).rejects.toMatchObject({
        status: 200,
        message: "Invalid compact session response",
      });
    }

    const malformedUndo: unknown[] = [
      null,
      [],
      { session_id: "", restored: false, turn: null },
      { session_id: "other", restored: false, turn: null },
      { session_id: "s1", restored: "no", turn: null },
      { session_id: "s1", restored: true, turn: null },
      { session_id: "s1", restored: true, turn: -1 },
      { session_id: "s1", restored: true, turn: 1.5 },
      { session_id: "s1", restored: true, turn: Number.MAX_SAFE_INTEGER + 1 },
      { session_id: "s1", restored: false, turn: 0 },
      { session_id: "s1", restored: false },
    ];
    for (const payload of malformedUndo) {
      const badClient = new HermesGatewayClient({
        baseUrl: "http://127.0.0.1:8787",
        fetchImpl: async () => new Response(JSON.stringify(payload), { status: 200 }),
      });
      await expect(badClient.undoSession("s1")).rejects.toMatchObject({
        status: 200,
        message: "Invalid undo session response",
      });
    }

    const errorCases: Array<{
      status: number;
      body: string;
      expectedLocked: boolean;
      call: (c: HermesGatewayClient) => Promise<unknown>;
    }> = [
      {
        status: 409,
        body: "installation is managed; write refused",
        expectedLocked: true,
        call: (c) => c.compactSession("s1"),
      },
      {
        status: 409,
        body: "unable to verify managed lock state",
        expectedLocked: true,
        call: (c) => c.undoSession("s1"),
      },
      {
        status: 409,
        body: "Session is busy or changed concurrently",
        expectedLocked: false,
        call: (c) => c.compactSession("s1"),
      },
      {
        status: 409,
        body: "Session compaction cancelled",
        expectedLocked: false,
        call: (c) => c.compactSession("s1"),
      },
      {
        status: 409,
        body: "Session is busy",
        expectedLocked: false,
        call: (c) => c.undoSession("s1"),
      },
      {
        status: 400,
        body: "Session compaction is unavailable",
        expectedLocked: false,
        call: (c) => c.compactSession("s1"),
      },
      {
        status: 400,
        body: "Checkpoint rollback is unavailable",
        expectedLocked: false,
        call: (c) => c.undoSession("s1"),
      },
      {
        status: 404,
        body: "Session not found",
        expectedLocked: false,
        call: (c) => c.compactSession("s1"),
      },
      {
        status: 404,
        body: "Checkpoint or session not found",
        expectedLocked: false,
        call: (c) => c.undoSession("s1"),
      },
      {
        status: 429,
        body: "Too many concurrent turns",
        expectedLocked: false,
        call: (c) => c.compactSession("s1"),
      },
      {
        status: 503,
        body: "Gateway is shutting down",
        expectedLocked: false,
        call: (c) => c.undoSession("s1"),
      },
    ];
    for (const testCase of errorCases) {
      const errClient = new HermesGatewayClient({
        baseUrl: "http://127.0.0.1:8787",
        bearerToken: secret,
        fetchImpl: async () =>
          new Response(JSON.stringify({ error: { message: testCase.body } }), {
            status: testCase.status,
            headers: { "Content-Type": "application/json" },
          }),
      });
      await expect(testCase.call(errClient)).rejects.toMatchObject({
        status: testCase.status,
        message: testCase.body,
        isManagedLocked: testCase.expectedLocked,
      });
    }

    const encodedSecret = encodeURIComponent(secret);
    const leakClient = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      bearerToken: secret,
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            error: { message: `Denied ${secret} and ${encodedSecret}` },
          }),
          { status: 401, headers: { "Content-Type": "application/json" } },
        ),
    });
    for (const op of [() => leakClient.compactSession("s1"), () => leakClient.undoSession("s1")]) {
      try {
        await op();
        expect.unreachable("expected GatewayApiError");
      } catch (err) {
        expect(err).toBeInstanceOf(GatewayApiError);
        const apiErr = err as GatewayApiError;
        expect(apiErr.status).toBe(401);
        expect(apiErr.message).not.toContain(secret);
        expect(apiErr.message).not.toContain(encodedSecret);
        expect(apiErr.message).toContain("[REDACTED]");
      }
    }
  });
});
