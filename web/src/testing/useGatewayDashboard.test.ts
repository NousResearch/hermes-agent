import { act, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { HermesGatewayClient } from "@/api/gatewayClient";
import type {
  ApprovalChoice,
  ApprovalRespondResult,
  ConnectionState,
  GatewayEventNotification,
  Message,
  SessionMetadata,
  TurnSendResult,
} from "@/api/types";
import { useGatewayDashboard } from "@/state/useGatewayDashboard";

interface FakeClientHandle {
  client: HermesGatewayClient;
  emit: (notification: GatewayEventNotification) => void;
  setConnectionState: (state: ConnectionState) => void;
  createSession: ReturnType<
    typeof vi.fn<(params?: { session_id?: string; model?: string }) => Promise<SessionMetadata>>
  >;
  getSessionHistory: ReturnType<typeof vi.fn<(sessionId: string) => Promise<Message[]>>>;
  sendTurn: ReturnType<
    typeof vi.fn<(sessionId: string, prompt: string) => Promise<TurnSendResult>>
  >;
  respondApproval: ReturnType<
    typeof vi.fn<
      (
        approvalId: string,
        choice: ApprovalChoice,
        sessionId?: string,
      ) => Promise<ApprovalRespondResult>
    >
  >;
  configure: ReturnType<
    typeof vi.fn<(update: { baseUrl?: string; bearerToken?: string; wsPath?: string }) => void>
  >;
  connect: ReturnType<typeof vi.fn<() => Promise<void>>>;
}

function createFakeClient(initialState: ConnectionState = "connected"): FakeClientHandle {
  let state: ConnectionState = initialState;
  const eventListeners = new Set<(notification: GatewayEventNotification) => void>();
  const stateListeners = new Set<(next: ConnectionState) => void>();

  const createSession = vi.fn<
    (params?: { session_id?: string; model?: string }) => Promise<SessionMetadata>
  >(async (params) => ({
    id: params?.session_id ?? "sess-new",
    title: "New",
    platform: "ws",
    provider: "gateway",
    model: params?.model ?? "hermes",
    cwd: "/",
    usage: { input_tokens: 0, output_tokens: 0 },
    message_count: 0,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
  }));
  const getSessionHistory = vi.fn<(sessionId: string) => Promise<Message[]>>(async () => []);
  const sendTurn = vi.fn<(sessionId: string, prompt: string) => Promise<TurnSendResult>>(
    async (sessionId) => ({
      session_id: sessionId,
      response: "done",
      usage: { input_tokens: 1, output_tokens: 1 },
    }),
  );
  const respondApproval = vi.fn<
    (
      approvalId: string,
      choice: ApprovalChoice,
      sessionId?: string,
    ) => Promise<ApprovalRespondResult>
  >(async (approvalId) => ({ approval_id: approvalId, accepted: true }));

  const configure =
    vi.fn<(update: { baseUrl?: string; bearerToken?: string; wsPath?: string }) => void>();
  const connect = vi.fn<() => Promise<void>>(async () => {
    state = "connected";
  });

  const stub = {
    baseUrl: "http://127.0.0.1:8787",
    get connectionState(): ConnectionState {
      return state;
    },
    activeWebSocketUrl: "ws://127.0.0.1:8787/ws",
    onEvent(listener: (notification: GatewayEventNotification) => void): () => void {
      eventListeners.add(listener);
      return () => eventListeners.delete(listener);
    },
    onStateChange(listener: (next: ConnectionState) => void): () => void {
      stateListeners.add(listener);
      return () => stateListeners.delete(listener);
    },
    getHealth: vi.fn(async () => ({
      health: { status: "ok", protocol: "hermes-gateway-v1", version: "0.2.0" },
      latencyMs: 1,
    })),
    connect,
    rpcHealth: vi.fn(async () => ({
      status: "ok",
      protocol: "hermes-gateway-v1",
      version: "0.2.0",
    })),
    listModels: vi.fn(async () => []),
    listCronJobs: vi.fn(async () => []),
    listToolsOptional: vi.fn(async () => null),
    listSkillsOptional: vi.fn(async () => null),
    listMemoryOptional: vi.fn(async () => null),
    listKanbanOptional: vi.fn(async () => null),
    listSessions: vi.fn(async () => []),
    createSession,
    getSessionHistory,
    sendTurn,
    respondApproval,
    disconnect: vi.fn(),
    configure,
  } as unknown as HermesGatewayClient;

  return {
    client: stub,
    emit(notification) {
      for (const listener of eventListeners) {
        listener(notification);
      }
    },
    setConnectionState(next) {
      state = next;
      for (const listener of stateListeners) {
        listener(next);
      }
    },
    createSession,
    getSessionHistory,
    sendTurn,
    respondApproval,
    configure,
    connect,
  };
}

function deferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (reason?: unknown) => void;
} {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

describe("useGatewayDashboard session isolation and approvals", () => {
  it("ignores non-approval events for other sessions and prunes only that session's approvals", async () => {
    const fake = createFakeClient("connected");
    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );

    await act(async () => {
      await result.current.selectSession("sess-b");
    });

    act(() => {
      fake.emit({
        sessionId: "sess-b",
        event: { type: "turn_started", session_id: "sess-b", turn: 1 },
      });
      fake.emit({
        sessionId: "sess-b",
        event: { type: "text_delta", delta: "active-B" },
      });
      fake.emit({
        sessionId: "sess-b",
        event: {
          type: "approval_requested",
          call_id: "call-b",
          tool: "terminal",
          command_preview: "ls",
          risk: "low",
          reason: "B prompt",
        },
      });
      fake.emit({
        sessionId: "sess-a",
        event: {
          type: "approval_requested",
          call_id: "call-a",
          tool: "terminal",
          command_preview: "rm -rf /",
          risk: "critical",
          reason: "A prompt",
        },
      });
    });

    expect(result.current.pendingApprovalCount).toBe(2);

    // Background session A streams and fails: must NOT affect B's state or B's approval,
    // but must prune A's queued approval.
    act(() => {
      fake.emit({
        sessionId: "sess-a",
        event: { type: "text_delta", delta: "LEAKED-FROM-A" },
      });
      fake.emit({
        sessionId: "sess-a",
        event: { type: "reasoning_delta", delta: "SECRET-REASONING-A" },
      });
      fake.emit({
        sessionId: "sess-a",
        event: { type: "tool_started", call_id: "t-a", name: "secret_tool", summary: "a" },
      });
      fake.emit({
        sessionId: "sess-a",
        event: { type: "turn_failed", session_id: "sess-a", error: "A exploded" },
      });
    });

    expect(result.current.isTurnRunning).toBe(true);
    expect(result.current.streamText).toBe("active-B");
    expect(result.current.streamReasoning).toBe("");
    expect(result.current.liveTools).toEqual([]);
    expect(result.current.lastError).toBeNull();
    expect(result.current.messages).toEqual([]);
    expect(result.current.pendingApprovalCount).toBe(1);
    expect(result.current.pendingApproval?.sessionId).toBe("sess-b");
    expect(result.current.pendingApproval?.callId).toBe("call-b");
  });

  it("queues overlapping approvals FIFO deduped by (sessionId, callId) and handles disconnected / accepted=false", async () => {
    const fake = createFakeClient("connected");
    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );

    await act(async () => {
      await result.current.selectSession("sess-a");
    });

    act(() => {
      fake.emit({
        sessionId: "sess-a",
        event: {
          type: "approval_requested",
          call_id: "shared-call",
          tool: "terminal",
          command_preview: "echo A",
          risk: "high",
          reason: "first",
        },
      });
      // Exact duplicate (sess-a, shared-call) is ignored.
      fake.emit({
        sessionId: "sess-a",
        event: {
          type: "approval_requested",
          call_id: "shared-call",
          tool: "terminal",
          command_preview: "echo A dup",
          risk: "high",
          reason: "dup",
        },
      });
      // Same call_id from sess-b is distinct and queued behind sess-a.
      fake.emit({
        sessionId: "sess-b",
        event: {
          type: "approval_requested",
          call_id: "shared-call",
          tool: "write_file",
          command_preview: "echo B",
          risk: "critical",
          reason: "second",
        },
      });
    });

    expect(result.current.pendingApprovalCount).toBe(2);
    expect(result.current.pendingApproval?.sessionId).toBe("sess-a");
    expect(result.current.pendingApproval?.tool).toBe("terminal");

    // Switching sessions must not silently discard queued approvals.
    await act(async () => {
      await result.current.selectSession("sess-b");
    });
    expect(result.current.pendingApprovalCount).toBe(2);
    expect(result.current.pendingApproval?.sessionId).toBe("sess-a");

    // Responding while disconnected fails with an error banner and keeps modal open.
    act(() => {
      fake.setConnectionState("disconnected");
    });
    await act(async () => {
      await result.current.respondApproval("shared-call", "deny");
    });
    expect(fake.respondApproval).not.toHaveBeenCalled();
    expect(result.current.pendingApprovalCount).toBe(2);
    expect(result.current.statusBanner?.level).toBe("error");
    expect(result.current.lastError).toMatch(/disconnected/i);

    // Reconnect: gateway returns accepted=false -> dequeues (sess-a, shared-call) and shows warning.
    act(() => {
      fake.setConnectionState("connected");
    });
    fake.respondApproval.mockResolvedValueOnce({ approval_id: "shared-call", accepted: false });
    await act(async () => {
      await result.current.respondApproval("shared-call", "approve_once");
    });
    expect(fake.respondApproval).toHaveBeenCalledWith("shared-call", "approve_once", "sess-a");
    expect(result.current.pendingApprovalCount).toBe(1);
    expect(result.current.pendingApproval?.sessionId).toBe("sess-b");
    expect(result.current.statusBanner?.level).toBe("warn");
    expect(result.current.statusBanner?.message).not.toContain("Approval decision sent");
  });

  it("drops stale selectSession and sendMessage completions after switching sessions", async () => {
    const fake = createFakeClient("connected");
    const historyA = deferred<Message[]>();
    const historyB = deferred<Message[]>();
    const turnA = deferred<TurnSendResult>();

    fake.getSessionHistory.mockImplementation((sessionId) =>
      sessionId === "sess-a" ? historyA.promise : historyB.promise,
    );
    fake.sendTurn.mockImplementation(() => turnA.promise);

    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );

    let selectAPromise!: Promise<void>;
    let selectBPromise!: Promise<void>;
    act(() => {
      selectAPromise = result.current.selectSession("sess-a");
      selectBPromise = result.current.selectSession("sess-b");
    });

    await act(async () => {
      historyB.resolve([{ role: "user", content: "msg-B", created_at: "2026-01-01T00:00:00Z" }]);
      await selectBPromise;
    });
    expect(result.current.activeSessionId).toBe("sess-b");
    expect(result.current.messages.map((m) => m.content)).toEqual(["msg-B"]);

    // Late history response from sess-a must not overwrite sess-b.
    await act(async () => {
      historyA.resolve([{ role: "user", content: "stale-A", created_at: "2026-01-01T00:00:00Z" }]);
      await selectAPromise;
    });
    expect(result.current.messages.map((m) => m.content)).toEqual(["msg-B"]);

    // Start a turn on sess-b, then switch to sess-a before the turn resolves.
    fake.getSessionHistory.mockResolvedValueOnce([
      { role: "user", content: "fresh-A", created_at: "2026-01-01T00:00:00Z" },
    ]);
    let sendPromise!: Promise<void>;
    act(() => {
      sendPromise = result.current.sendMessage("prompt-for-B");
    });
    await act(async () => {
      await result.current.selectSession("sess-a");
    });
    expect(result.current.messages.map((m) => m.content)).toEqual(["fresh-A"]);

    await act(async () => {
      turnA.resolve({
        session_id: "sess-b",
        response: "stale-reply-for-B",
        usage: { input_tokens: 1, output_tokens: 1 },
      });
      await sendPromise;
    });
    expect(result.current.activeSessionId).toBe("sess-a");
    expect(result.current.messages.map((m) => m.content)).toEqual(["fresh-A"]);
  });

  it("resets latches on createSession/disconnect and ignores stale createSession", async () => {
    const fake = createFakeClient("connected");
    const slowHistory = deferred<Message[]>();
    fake.getSessionHistory.mockReturnValueOnce(slowHistory.promise);

    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );

    let pendingSelect!: Promise<void>;
    act(() => {
      pendingSelect = result.current.selectSession("sess-a");
      fake.emit({
        sessionId: "sess-a",
        event: { type: "turn_started", session_id: "sess-a", turn: 1 },
      });
      fake.emit({ sessionId: "sess-a", event: { type: "text_delta", delta: "partial" } });
    });
    expect(result.current.isTurnRunning).toBe(true);
    expect(result.current.loadingHistory).toBe(true);

    // createSession clears isTurnRunning, loadingHistory, and streaming buffers.
    await act(async () => {
      await result.current.createSession("hermes");
    });
    expect(result.current.activeSessionId).toBe("sess-new");
    expect(result.current.isTurnRunning).toBe(false);
    expect(result.current.loadingHistory).toBe(false);
    expect(result.current.streamText).toBe("");

    await act(async () => {
      slowHistory.resolve([]);
      await pendingSelect;
    });

    // Stale createSession resolving after a concurrent disconnect does not overwrite activeSessionId.
    const slowCreate = deferred<SessionMetadata>();
    fake.createSession.mockReturnValueOnce(slowCreate.promise);
    let createPromise!: Promise<SessionMetadata | null>;
    act(() => {
      createPromise = result.current.createSession("hermes");
    });
    act(() => {
      fake.setConnectionState("disconnected");
      result.current.disconnectGateway();
    });
    expect(result.current.loadingHistory).toBe(false);
    await act(async () => {
      slowCreate.resolve({
        id: "sess-stale-created",
        title: "Stale",
        platform: "ws",
        provider: "gateway",
        model: "hermes",
        cwd: "/",
        usage: { input_tokens: 0, output_tokens: 0 },
        message_count: 0,
        created_at: "2026-01-01T00:00:00Z",
        updated_at: "2026-01-01T00:00:00Z",
      });
      expect(await createPromise).toBeNull();
    });
    expect(result.current.activeSessionId).not.toBe("sess-stale-created");
  });

  it("handles session_switched with empty envelope sessionId and resets latches", async () => {
    const fake = createFakeClient("connected");
    const slowHistory = deferred<Message[]>();
    fake.getSessionHistory.mockReturnValueOnce(slowHistory.promise);

    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );

    let pendingSelect!: Promise<void>;
    act(() => {
      pendingSelect = result.current.selectSession("sess-a");
      fake.emit({
        sessionId: "sess-a",
        event: { type: "turn_started", session_id: "sess-a", turn: 1 },
      });
      fake.emit({ sessionId: "sess-a", event: { type: "text_delta", delta: "in-flight" } });
    });
    expect(result.current.isTurnRunning).toBe(true);
    expect(result.current.loadingHistory).toBe(true);

    act(() => {
      fake.emit({
        sessionId: "",
        event: {
          type: "session_switched",
          session_id: "sess-target",
          title: "Target",
          usage: { input_tokens: 0, output_tokens: 0 },
        },
      });
    });

    expect(result.current.activeSessionId).toBe("sess-target");
    expect(result.current.isTurnRunning).toBe(false);
    expect(result.current.loadingHistory).toBe(false);
    expect(result.current.streamText).toBe("");

    await act(async () => {
      slowHistory.resolve([]);
      await pendingSelect;
    });
  });

  it("deduplicates rapid concurrent respondApproval calls for the same (sessionId, callId)", async () => {
    const fake = createFakeClient("connected");
    const rpc = deferred<ApprovalRespondResult>();
    fake.respondApproval.mockReturnValueOnce(rpc.promise);

    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );

    act(() => {
      fake.emit({
        sessionId: "sess-a",
        event: {
          type: "approval_requested",
          call_id: "call-1",
          tool: "terminal",
          command_preview: "ls",
          risk: "low",
          reason: "check",
        },
      });
    });

    let p1!: Promise<void>;
    let p2!: Promise<void>;
    act(() => {
      p1 = result.current.respondApproval("call-1", "approve_once");
      p2 = result.current.respondApproval("call-1", "approve_once");
    });
    expect(fake.respondApproval).toHaveBeenCalledTimes(1);
    expect(result.current.respondingApproval).toBe(true);

    await act(async () => {
      rpc.resolve({ approval_id: "call-1", accepted: true });
      await Promise.all([p1, p2]);
    });
    expect(fake.respondApproval).toHaveBeenCalledTimes(1);
    expect(result.current.respondingApproval).toBe(false);
    expect(result.current.pendingApprovalCount).toBe(0);
  });

  it("clears reused bearer token on origin change, preserves explicit new tokens, and rejects invalid URLs", async () => {
    window.sessionStorage.clear();
    const fake = createFakeClient("disconnected");
    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );

    try {
      // Save initial token on http://127.0.0.1:8787.
      await act(async () => {
        await result.current.updateConnectionSettings(
          "http://127.0.0.1:8787",
          "tok-origin-a",
          true,
        );
      });
      expect(result.current.bearerToken).toBe("tok-origin-a");
      expect(window.sessionStorage.getItem("hermes.gateway.bearerToken")).toBe("tok-origin-a");
      expect(fake.configure).toHaveBeenLastCalledWith({
        baseUrl: "http://127.0.0.1:8787",
        bearerToken: "tok-origin-a",
      });

      // Same-origin subpath change retains the token without warning.
      await act(async () => {
        await result.current.updateConnectionSettings(
          "http://127.0.0.1:8787/gw",
          "tok-origin-a",
          true,
        );
      });
      expect(result.current.bearerToken).toBe("tok-origin-a");
      expect(result.current.statusBanner).toBeNull();

      // Switching to a different origin with the same token clears it and warns.
      await act(async () => {
        await result.current.updateConnectionSettings(
          "https://gateway-b.example",
          "tok-origin-a",
          true,
        );
      });
      expect(result.current.gatewayUrl).toBe("https://gateway-b.example");
      expect(result.current.bearerToken).toBe("");
      expect(window.sessionStorage.getItem("hermes.gateway.bearerToken")).toBeNull();
      expect(fake.configure).toHaveBeenLastCalledWith({
        baseUrl: "https://gateway-b.example",
        bearerToken: "",
      });
      expect(result.current.statusBanner?.level).toBe("warn");
      expect(result.current.statusBanner?.message).toMatch(/origin changed/i);

      // Switching origin while explicitly supplying a distinct token uses the new token.
      await act(async () => {
        await result.current.updateConnectionSettings(
          "https://gateway-c.example",
          "tok-origin-c",
          true,
        );
      });
      expect(result.current.bearerToken).toBe("tok-origin-c");
      expect(fake.configure).toHaveBeenLastCalledWith({
        baseUrl: "https://gateway-c.example",
        bearerToken: "tok-origin-c",
      });

      // Cleartext non-loopback http:// URL sets error banner without throwing or mutating client.
      const configureCallsBefore = fake.configure.mock.calls.length;
      const connectCallsBefore = fake.connect.mock.calls.length;
      await act(async () => {
        await result.current.updateConnectionSettings(
          "http://insecure.example:8787",
          "tok-origin-c",
          true,
        );
      });
      expect(fake.configure.mock.calls.length).toBe(configureCallsBefore);
      expect(fake.connect.mock.calls.length).toBe(connectCallsBefore);
      expect(result.current.gatewayUrl).toBe("https://gateway-c.example");
      expect(result.current.statusBanner?.level).toBe("error");
      expect(result.current.lastError).toMatch(/loopback/i);
    } finally {
      window.sessionStorage.clear();
    }
  });
});
