import { act, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { GatewayApiError, type HermesGatewayClient } from "@/api/gatewayClient";
import type {
  ApprovalChoice,
  ApprovalRespondResult,
  CompactSessionResponse,
  ConnectionState,
  CreateJobRequest,
  CronJobRecord,
  CronRunRecord,
  DashboardMemoryEntry,
  ForkSessionRequest,
  GatewayConfigResponse,
  GatewayEventNotification,
  GatewayStatusResponse,
  JobToggleResponse,
  MemoryScope,
  MemorySearchResponse,
  Message,
  OpenAiModelEntry,
  PairingStatusResponse,
  SessionMetadata,
  SetSessionModelResponse,
  SkillsResponse,
  ToolsetsResponse,
  TurnSendResult,
  UndoSessionResponse,
  UpsertMemoryRequest,
} from "@/api/types";
import { useGatewayDashboard } from "@/state/useGatewayDashboard";

interface FakeClientHandle {
  client: HermesGatewayClient;
  emit: (notification: GatewayEventNotification) => void;
  setConnectionState: (state: ConnectionState) => void;
  listSessions: ReturnType<
    typeof vi.fn<(params?: { limit?: number; offset?: number }) => Promise<SessionMetadata[]>>
  >;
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
  listModels: ReturnType<typeof vi.fn<() => Promise<OpenAiModelEntry[]>>>;
  listToolsets: ReturnType<typeof vi.fn<() => Promise<ToolsetsResponse>>>;
  listSkills: ReturnType<typeof vi.fn<() => Promise<SkillsResponse>>>;
  getStatus: ReturnType<typeof vi.fn<() => Promise<GatewayStatusResponse>>>;
  getConfig: ReturnType<typeof vi.fn<() => Promise<GatewayConfigResponse>>>;
  getPairingStatus: ReturnType<typeof vi.fn<() => Promise<PairingStatusResponse>>>;
  setSessionModel: ReturnType<
    typeof vi.fn<(sessionId: string, model: string) => Promise<SetSessionModelResponse>>
  >;
  compactSession: ReturnType<typeof vi.fn<(sessionId: string) => Promise<CompactSessionResponse>>>;
  undoSession: ReturnType<typeof vi.fn<(sessionId: string) => Promise<UndoSessionResponse>>>;
  forkSession: ReturnType<
    typeof vi.fn<(id: string, body?: ForkSessionRequest) => Promise<SessionMetadata>>
  >;
  deleteSession: ReturnType<typeof vi.fn<(id: string) => Promise<void>>>;
  createJob: ReturnType<typeof vi.fn<(body: CreateJobRequest) => Promise<CronJobRecord>>>;
  deleteJob: ReturnType<typeof vi.fn<(id: string) => Promise<void>>>;
  pauseJob: ReturnType<typeof vi.fn<(id: string) => Promise<JobToggleResponse>>>;
  resumeJob: ReturnType<typeof vi.fn<(id: string) => Promise<JobToggleResponse>>>;
  runJob: ReturnType<typeof vi.fn<(id: string) => Promise<CronRunRecord>>>;
  getJobRuns: ReturnType<typeof vi.fn<(id: string, limit?: number) => Promise<CronRunRecord[]>>>;
  listMemory: ReturnType<
    typeof vi.fn<(scope?: MemoryScope, limit?: number) => Promise<DashboardMemoryEntry[]>>
  >;
  searchMemory: ReturnType<
    typeof vi.fn<
      (query: string, scope?: MemoryScope, limit?: number) => Promise<MemorySearchResponse>
    >
  >;
  upsertMemory: ReturnType<
    typeof vi.fn<(body: UpsertMemoryRequest) => Promise<DashboardMemoryEntry>>
  >;
  deleteMemory: ReturnType<typeof vi.fn<(scope: MemoryScope, key: string) => Promise<void>>>;
}

function createFakeClient(initialState: ConnectionState = "connected"): FakeClientHandle {
  let state: ConnectionState = initialState;
  const eventListeners = new Set<(notification: GatewayEventNotification) => void>();
  const stateListeners = new Set<(next: ConnectionState) => void>();

  const listSessions = vi.fn<
    (params?: { limit?: number; offset?: number }) => Promise<SessionMetadata[]>
  >(async () => []);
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
  const listModels = vi.fn<() => Promise<OpenAiModelEntry[]>>(async () => []);
  const listToolsets = vi.fn<() => Promise<ToolsetsResponse>>(async () => ({
    toolsets: [],
    count: 0,
    total_tools: 0,
  }));
  const listSkills = vi.fn<() => Promise<SkillsResponse>>(async () => ({
    skills: [],
    count: 0,
  }));
  const setSessionModel = vi.fn<
    (sessionId: string, model: string) => Promise<SetSessionModelResponse>
  >(async (sessionId, model) => ({
    session_id: sessionId,
    model,
    scope: "agent",
  }));
  const compactSession = vi.fn<(sessionId: string) => Promise<CompactSessionResponse>>(
    async (sessionId) => ({
      session_id: sessionId,
      compressed: true,
      before_messages: 10,
      after_messages: 4,
    }),
  );
  const undoSession = vi.fn<(sessionId: string) => Promise<UndoSessionResponse>>(
    async (sessionId) => ({
      session_id: sessionId,
      restored: true,
      turn: 2,
    }),
  );
  const getStatus = vi.fn<() => Promise<GatewayStatusResponse>>(async () => ({
    status: "ok",
    version: "0.2.0",
    session_count: 0,
    job_count: 0,
  }));
  const getConfig = vi.fn<() => Promise<GatewayConfigResponse>>(async () => ({
    bind: "127.0.0.1",
    port: 8787,
    enable_openai_api: true,
    allow_from_count: 0,
    allow_admin_from_count: 0,
    whatsapp_configured: false,
    msgraph_configured: false,
    memory_enabled: true,
    memory_max_entries: 500,
    cron_max_concurrency: 4,
    cron_job_timeout_secs: 120,
    managed_locked: false,
  }));
  const getPairingStatus = vi.fn<() => Promise<PairingStatusResponse>>(async () => ({
    tracked_senders: 0,
    locked: false,
  }));
  const forkSession = vi.fn<(id: string, body?: ForkSessionRequest) => Promise<SessionMetadata>>(
    async (id, body) => ({
      id: `${id}-fork`,
      title: body?.title ?? "Forked",
      platform: "ws",
      provider: "gateway",
      model: "hermes",
      cwd: "/",
      parent_session_id: id,
      usage: { input_tokens: 0, output_tokens: 0 },
      message_count: 0,
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
    }),
  );
  const deleteSession = vi.fn<(id: string) => Promise<void>>(async () => {});
  const createJob = vi.fn<(body: CreateJobRequest) => Promise<CronJobRecord>>(async (body) => ({
    id: "job-created",
    name: body.name,
    schedule: body.schedule,
    prompt: body.prompt,
    platform: body.platform ?? "cli",
    target: body.target ?? null,
    enabled: true,
    created_at: "2026-01-01T00:00:00Z",
  }));
  const deleteJob = vi.fn<(id: string) => Promise<void>>(async () => {});
  const pauseJob = vi.fn<(id: string) => Promise<JobToggleResponse>>(async (id) => ({
    id,
    enabled: false,
  }));
  const resumeJob = vi.fn<(id: string) => Promise<JobToggleResponse>>(async (id) => ({
    id,
    enabled: true,
  }));
  const runJob = vi.fn<(id: string) => Promise<CronRunRecord>>(async (id) => ({
    id: 100,
    job_id: id,
    started_at: "2026-01-01T00:00:00Z",
    finished_at: "2026-01-01T00:00:01Z",
    status: "success",
    summary: "ok",
  }));
  const getJobRuns = vi.fn<(id: string, limit?: number) => Promise<CronRunRecord[]>>(
    async () => [],
  );
  const listMemory = vi.fn<
    (scope?: MemoryScope, limit?: number) => Promise<DashboardMemoryEntry[]>
  >(async () => []);
  const searchMemory = vi.fn<
    (query: string, scope?: MemoryScope, limit?: number) => Promise<MemorySearchResponse>
  >(async () => ({ entries: [], count: 0 }));
  const upsertMemory = vi.fn<(body: UpsertMemoryRequest) => Promise<DashboardMemoryEntry>>(
    async (body) => ({
      id: `mem-${body.scope}-${body.key}`,
      scope: body.scope,
      key: body.key,
      content: body.content,
      tags: body.tags ?? [],
      updated_at: "2026-01-01T00:00:00Z",
    }),
  );
  const deleteMemory = vi.fn<(scope: MemoryScope, key: string) => Promise<void>>(async () => {});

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
    listModels,
    listToolsets,
    listSkills,
    listCronJobs: vi.fn(async () => []),
    listToolsOptional: vi.fn(async () => null),
    listMemoryOptional: vi.fn(async () => null),
    listKanbanOptional: vi.fn(async () => null),
    listSessions,
    createSession,
    getSessionHistory,
    sendTurn,
    respondApproval,
    disconnect: vi.fn(),
    configure,
    getStatus,
    getConfig,
    getPairingStatus,
    setSessionModel,
    compactSession,
    undoSession,
    forkSession,
    deleteSession,
    createJob,
    deleteJob,
    pauseJob,
    resumeJob,
    runJob,
    getJobRuns,
    listMemory,
    searchMemory,
    upsertMemory,
    deleteMemory,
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
    listSessions,
    createSession,
    getSessionHistory,
    sendTurn,
    respondApproval,
    configure,
    connect,
    listModels,
    listToolsets,
    listSkills,
    getStatus,
    getConfig,
    getPairingStatus,
    setSessionModel,
    compactSession,
    undoSession,
    forkSession,
    deleteSession,
    createJob,
    deleteJob,
    pauseJob,
    resumeJob,
    runJob,
    getJobRuns,
    listMemory,
    searchMemory,
    upsertMemory,
    deleteMemory,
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

  it("handles REST session fork/delete, cron CRUD, memory CRUD/404, pairing status, and 409 managed lock", async () => {
    const fake = createFakeClient("connected");
    fake.getStatus.mockResolvedValue({
      status: "ok",
      version: "0.2.0",
      session_count: 1,
      job_count: 0,
    });
    fake.getPairingStatus.mockResolvedValue({ tracked_senders: 2, locked: true });
    fake.listMemory.mockResolvedValue([
      {
        id: "m-1",
        scope: "agent",
        key: "region",
        content: "eu-west-2",
        tags: ["ops"],
        updated_at: "2026-12-17T00:00:00Z",
      },
    ]);

    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );

    await act(async () => {
      await result.current.refreshOperations();
    });
    expect(result.current.gatewayStatus).toEqual({
      status: "ok",
      version: "0.2.0",
      session_count: 1,
      job_count: 0,
    });
    expect(result.current.pairingStatus).toEqual({ tracked_senders: 2, locked: true });
    expect(result.current.memoryDisabled).toBe(false);
    expect(result.current.memory).toHaveLength(1);
    expect(result.current.memory[0]?.content).toBe("eu-west-2");

    // Memory upsert & delete
    await act(async () => {
      await result.current.upsertMemory({
        scope: "user",
        key: "tz",
        content: "UTC",
        tags: ["pref"],
      });
    });
    expect(result.current.memory).toHaveLength(2);

    await act(async () => {
      await result.current.deleteMemory("user", "tz");
    });
    expect(result.current.memory).toHaveLength(1);

    // 404 memory disabled state
    fake.listMemory.mockRejectedValueOnce(new GatewayApiError(404, "Memory is disabled"));
    await act(async () => {
      await result.current.refreshMemory();
    });
    expect(result.current.memoryDisabled).toBe(true);
    expect(result.current.memory).toHaveLength(0);

    // Cron create omits `enabled` on the wire and pauses immediately when enabled=false
    await act(async () => {
      await result.current.createJob({
        name: "Disabled Sweep",
        schedule: "0 3 * * *",
        prompt: "Check logs",
        enabled: false,
      });
    });
    expect(fake.createJob).toHaveBeenCalledWith({
      name: "Disabled Sweep",
      schedule: "0 3 * * *",
      prompt: "Check logs",
    });
    expect(fake.pauseJob).toHaveBeenCalledWith("job-created");
    expect(result.current.cronJobs[0]?.enabled).toBe(false);

    await act(async () => {
      await result.current.resumeJob("job-created");
    });
    expect(result.current.cronJobs[0]?.enabled).toBe(true);

    // 409 Conflict transitions dashboard into managed-locked read-only mode
    fake.deleteJob.mockRejectedValueOnce(
      new GatewayApiError(409, "installation is managed; write refused"),
    );
    let deleted = true;
    await act(async () => {
      deleted = await result.current.deleteJob("job-created");
    });
    expect(deleted).toBe(false);
    expect(result.current.managedLocked).toBe(true);
    expect(result.current.managedLockMessage).toBe("installation is managed; write refused");
    expect(result.current.cronJobs).toHaveLength(1);

    // Fork and delete session (clears active session)
    await act(async () => {
      await result.current.forkSession("sess-1", { title: "Branch" });
    });
    expect(result.current.activeSessionId).toBe("sess-1-fork");
    expect(result.current.sessions.some((s) => s.id === "sess-1-fork")).toBe(true);

    await act(async () => {
      await result.current.deleteSession("sess-1-fork");
    });
    expect(result.current.activeSessionId).toBeNull();
    expect(result.current.sessions.some((s) => s.id === "sess-1-fork")).toBe(false);

    // Disconnect clears managed lock and pairing status
    act(() => {
      result.current.disconnectGateway();
    });
    expect(result.current.managedLocked).toBe(false);
    expect(result.current.pairingStatus).toBeNull();
  });

  it("drops stale REST results across unexpected disconnect and reports partial-success createJob pause failure", async () => {
    const fake = createFakeClient("connected");
    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );

    // createJob(enabled: false) where pauseJob fails must report created + enabled state
    // and preserve isManagedLocked=false for generic 409 Conflict (even if job name contains "lock").
    fake.pauseJob.mockRejectedValueOnce(new GatewayApiError(409, "Conflict"));
    await act(async () => {
      await result.current.createJob({
        name: "lock-audit",
        schedule: "0 4 * * *",
        prompt: "Inspect locks",
        enabled: false,
      });
    });
    expect(result.current.cronJobs[0]?.enabled).toBe(true);
    expect(result.current.managedLocked).toBe(false);
    expect(result.current.lastError).toContain('Job "lock-audit" was created (currently enabled)');
    expect(result.current.lastError).toContain("Conflict");

    // Lock state + in-flight refreshMemory + in-flight pauseJob are discarded on unexpected disconnect
    fake.getPairingStatus.mockResolvedValueOnce({ tracked_senders: 5, locked: true });
    await act(async () => {
      await result.current.refreshOperations();
    });
    expect(result.current.pairingStatus).toEqual({ tracked_senders: 5, locked: true });

    const lateMemory = deferred<DashboardMemoryEntry[]>();
    const latePause = deferred<JobToggleResponse>();
    fake.listMemory.mockReturnValueOnce(lateMemory.promise);
    fake.pauseJob.mockReturnValueOnce(latePause.promise);

    let memPromise!: Promise<void>;
    let pausePromise!: Promise<JobToggleResponse | null>;
    act(() => {
      memPromise = result.current.refreshMemory("agent");
      pausePromise = result.current.pauseJob("job-created");
    });

    // Unexpected disconnect via onStateChange resets live admin state and bumps epoch
    act(() => {
      fake.setConnectionState("disconnected");
    });
    expect(result.current.pairingStatus).toBeNull();
    expect(result.current.managedLocked).toBe(false);

    await act(async () => {
      lateMemory.resolve([
        {
          id: "stale",
          scope: "agent",
          key: "stale.key",
          content: "should not appear",
          tags: [],
          updated_at: "2026-12-17T00:00:00Z",
        },
      ]);
      latePause.reject(new GatewayApiError(409, "installation is managed; write refused"));
      await Promise.all([memPromise, pausePromise]);
    });

    expect(result.current.memory.some((entry) => entry.id === "stale")).toBe(false);
    expect(result.current.managedLocked).toBe(false);
  });

  it("syncs managed_locked from getConfig, guards runJob by epoch, and guards searchMemory by seq and 404 disabled", async () => {
    const fake = createFakeClient("disconnected");
    const lockedConfig: GatewayConfigResponse = {
      bind: "127.0.0.1",
      port: 8787,
      enable_openai_api: true,
      allow_from_count: 1,
      allow_admin_from_count: 1,
      whatsapp_configured: false,
      msgraph_configured: false,
      memory_enabled: true,
      memory_max_entries: 250,
      cron_max_concurrency: 2,
      cron_job_timeout_secs: 60,
      managed_locked: true,
    };
    fake.getConfig.mockResolvedValueOnce(lockedConfig);

    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );

    await act(async () => {
      await result.current.connectGateway();
    });
    expect(result.current.gatewayConfig).toEqual(lockedConfig);
    expect(result.current.managedLocked).toBe(true);
    expect(result.current.managedLockMessage).toBe("Gateway is managed (read-only).");

    // managed_locked: false clears managedLocked and message
    fake.getConfig.mockResolvedValueOnce({ ...lockedConfig, managed_locked: false });
    await act(async () => {
      await result.current.refreshOperations();
    });
    expect(result.current.managedLocked).toBe(false);
    expect(result.current.managedLockMessage).toBeNull();

    // searchMemory stale-seq guard: slower earlier search must not overwrite newer result
    const firstSearch = deferred<MemorySearchResponse>();
    const secondSearch = deferred<MemorySearchResponse>();
    fake.searchMemory.mockReturnValueOnce(firstSearch.promise);
    fake.searchMemory.mockReturnValueOnce(secondSearch.promise);
    let s1!: Promise<boolean>;
    let s2!: Promise<boolean>;
    act(() => {
      s1 = result.current.searchMemory("old", "agent");
      s2 = result.current.searchMemory("new", "agent");
    });
    let s2Ok = false;
    await act(async () => {
      secondSearch.resolve({
        entries: [
          {
            id: "m-new",
            scope: "agent",
            key: "fresh",
            content: "new-val",
            tags: [],
            updated_at: "2026-12-17T02:00:00Z",
          },
        ],
        count: 1,
      });
      s2Ok = await s2;
    });
    expect(s2Ok).toBe(true);
    expect(result.current.memory.map((entry) => entry.id)).toEqual(["m-new"]);
    let s1Ok = true;
    await act(async () => {
      firstSearch.resolve({
        entries: [
          {
            id: "m-old",
            scope: "agent",
            key: "stale",
            content: "old-val",
            tags: [],
            updated_at: "2026-12-17T01:00:00Z",
          },
        ],
        count: 1,
      });
      s1Ok = await s1;
    });
    expect(s1Ok).toBe(false);
    expect(result.current.memory.map((entry) => entry.id)).toEqual(["m-new"]);

    // searchMemory error returns false
    fake.searchMemory.mockRejectedValueOnce(new GatewayApiError(500, "Search failed"));
    let errOk = true;
    await act(async () => {
      errOk = await result.current.searchMemory("boom");
    });
    expect(errOk).toBe(false);
    expect(result.current.lastError).toBe("Search failed");

    // searchMemory 404 "disabled" clears memory, marks memoryDisabled, and returns false
    fake.searchMemory.mockRejectedValueOnce(new GatewayApiError(404, "Memory is disabled"));
    let disabledOk = true;
    await act(async () => {
      disabledOk = await result.current.searchMemory("anything");
    });
    expect(disabledOk).toBe(false);
    expect(result.current.memoryDisabled).toBe(true);
    expect(result.current.memory).toHaveLength(0);

    // runJob generic 409 Conflict does not latch managedLocked
    fake.runJob.mockRejectedValueOnce(new GatewayApiError(409, "Conflict"));
    await act(async () => {
      expect(await result.current.runJob("job-1")).toBeNull();
    });
    expect(result.current.managedLocked).toBe(false);
    expect(result.current.lastError).toBe("Conflict");

    // runJob epoch guard across unexpected disconnect
    const lateRun = deferred<CronRunRecord>();
    fake.runJob.mockReturnValueOnce(lateRun.promise);
    let runPromise!: Promise<CronRunRecord | null>;
    act(() => {
      runPromise = result.current.runJob("job-1");
    });
    act(() => {
      fake.setConnectionState("disconnected");
    });
    expect(result.current.gatewayConfig).toBeNull();
    let runResult: CronRunRecord | null = {
      id: 1,
      job_id: "x",
      started_at: "",
      status: "ok",
      summary: "",
    };
    await act(async () => {
      lateRun.resolve({
        id: 77,
        job_id: "job-1",
        started_at: "2026-12-17T02:00:00Z",
        finished_at: "2026-12-17T02:00:02Z",
        status: "success",
        summary: "late",
      });
      runResult = await runPromise;
    });
    expect(runResult).toBeNull();
    expect(result.current.managedLocked).toBe(false);
  });

  it("loads and resets toolsets with seq guards, and handles switchSessionModel success, 409 lock, errors, and stale guards", async () => {
    const fake = createFakeClient("disconnected");
    const initialToolsets: ToolsetsResponse = {
      toolsets: [{ name: "core", tool_count: 1, tools: ["read_file"] }],
      count: 1,
      total_tools: 1,
    };
    fake.listToolsets.mockResolvedValueOnce(initialToolsets);
    fake.listModels.mockResolvedValueOnce([
      { id: "hermes", object: "model", created: 1, owned_by: "system" },
    ]);

    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );

    // Disconnected returns false without calling client
    await act(async () => {
      expect(await result.current.refreshToolsets()).toBe(false);
      expect(await result.current.switchSessionModel("sess-1", "gpt-4o")).toBeNull();
    });
    expect(fake.setSessionModel).not.toHaveBeenCalled();

    await act(async () => {
      await result.current.connectGateway();
    });
    expect(result.current.toolsets).toEqual(initialToolsets);
    expect(result.current.toolsetsLoading).toBe(false);
    expect(result.current.toolsetsError).toBeNull();

    // Stale-sequence suppression on refreshToolsets (including #1 resolving before #2 keeps loading true)
    const firstTs = deferred<ToolsetsResponse>();
    const secondTs = deferred<ToolsetsResponse>();
    fake.listToolsets.mockReturnValueOnce(firstTs.promise).mockReturnValueOnce(secondTs.promise);
    let ts1!: Promise<boolean>;
    let ts2!: Promise<boolean>;
    act(() => {
      ts1 = result.current.refreshToolsets();
      ts2 = result.current.refreshToolsets();
    });
    expect(result.current.toolsetsLoading).toBe(true);
    await act(async () => {
      firstTs.resolve({
        toolsets: [{ name: "stale", tool_count: 0, tools: [] }],
        count: 1,
        total_tools: 0,
      });
      expect(await ts1).toBe(false);
    });
    expect(result.current.toolsetsLoading).toBe(true);
    expect(result.current.toolsets).toEqual(initialToolsets);
    const freshToolsets: ToolsetsResponse = {
      toolsets: [{ name: "web", tool_count: 2, tools: ["web_fetch", "web_search"] }],
      count: 1,
      total_tools: 2,
    };
    await act(async () => {
      secondTs.resolve(freshToolsets);
      expect(await ts2).toBe(true);
    });
    expect(result.current.toolsets).toEqual(freshToolsets);
    expect(result.current.toolsetsLoading).toBe(false);

    // switchSessionModel success returns response, updates selectedModel & refreshes availableModels
    fake.setSessionModel.mockResolvedValueOnce({
      session_id: "sess-1",
      model: "claude-sonnet-4",
      scope: "agent",
    });
    fake.listModels.mockResolvedValueOnce([
      { id: "hermes", object: "model", created: 1, owned_by: "system" },
      { id: "claude-sonnet-4", object: "model", created: 2, owned_by: "anthropic" },
    ]);
    await act(async () => {
      expect(await result.current.switchSessionModel("sess-1", "claude-sonnet-4")).toEqual({
        session_id: "sess-1",
        model: "claude-sonnet-4",
        scope: "agent",
      });
    });
    expect(result.current.selectedModel).toBe("claude-sonnet-4");
    expect(result.current.availableModels).toEqual(["hermes", "claude-sonnet-4"]);
    expect(result.current.lastError).toBeNull();

    // switchSessionModel still returns result and keeps result.model when follow-up listModels() rejects
    fake.setSessionModel.mockResolvedValueOnce({
      session_id: "sess-1",
      model: "gemini-2.5-pro",
      scope: "agent",
    });
    fake.listModels.mockRejectedValueOnce(new Error("models endpoint down"));
    await act(async () => {
      expect(await result.current.switchSessionModel("sess-1", "gemini-2.5-pro")).toEqual({
        session_id: "sess-1",
        model: "gemini-2.5-pro",
        scope: "agent",
      });
    });
    expect(result.current.selectedModel).toBe("gemini-2.5-pro");
    expect(result.current.availableModels).toContain("gemini-2.5-pro");

    // Non-lock error returns null and surfaces message without latching managedLocked
    fake.setSessionModel.mockRejectedValueOnce(new GatewayApiError(404, "Session not found"));
    await act(async () => {
      expect(await result.current.switchSessionModel("missing", "gpt-4o")).toBeNull();
    });
    expect(result.current.managedLocked).toBe(false);
    expect(result.current.lastError).toBe("Session not found");

    // 409 managed lock returns null and sets managedLocked
    fake.setSessionModel.mockRejectedValueOnce(
      new GatewayApiError(409, "installation is managed; write refused"),
    );
    await act(async () => {
      expect(await result.current.switchSessionModel("sess-1", "gpt-4o")).toBeNull();
    });
    expect(result.current.managedLocked).toBe(true);
    expect(result.current.lastError).toBe("installation is managed; write refused");

    // Stale-sequence guard on switchSessionModel
    const firstSwitch = deferred<SetSessionModelResponse>();
    const secondSwitch = deferred<SetSessionModelResponse>();
    fake.setSessionModel
      .mockReturnValueOnce(firstSwitch.promise)
      .mockReturnValueOnce(secondSwitch.promise);
    let sw1!: Promise<SetSessionModelResponse | null>;
    let sw2!: Promise<SetSessionModelResponse | null>;
    act(() => {
      sw1 = result.current.switchSessionModel("sess-1", "old-model");
      sw2 = result.current.switchSessionModel("sess-1", "new-model");
    });
    await act(async () => {
      secondSwitch.resolve({ session_id: "sess-1", model: "new-model", scope: "agent" });
      expect(await sw2).toEqual({ session_id: "sess-1", model: "new-model", scope: "agent" });
    });
    expect(result.current.selectedModel).toBe("new-model");
    await act(async () => {
      firstSwitch.resolve({ session_id: "sess-1", model: "old-model", scope: "agent" });
      expect(await sw1).toBeNull();
    });
    expect(result.current.selectedModel).toBe("new-model");

    // Unexpected disconnect resets toolsets and suppresses stale in-flight switchSessionModel
    const lateSwitch = deferred<SetSessionModelResponse>();
    fake.setSessionModel.mockReturnValueOnce(lateSwitch.promise);
    let latePromise!: Promise<SetSessionModelResponse | null>;
    act(() => {
      latePromise = result.current.switchSessionModel("sess-1", "ghost-model");
    });
    act(() => {
      fake.setConnectionState("disconnected");
    });
    expect(result.current.toolsets).toBeNull();
    expect(result.current.toolsetsError).toBeNull();
    expect(result.current.toolsetsLoading).toBe(false);
    expect(result.current.managedLocked).toBe(false);
    await act(async () => {
      lateSwitch.resolve({ session_id: "sess-1", model: "ghost-model", scope: "agent" });
      expect(await latePromise).toBeNull();
    });
    expect(result.current.selectedModel).toBe("new-model");

    // Older connectGateway listModels() resolving after switchSessionModel() does not overwrite new model
    const slowConnectModels = deferred<OpenAiModelEntry[]>();
    fake.listModels.mockReturnValueOnce(slowConnectModels.promise);
    let reconnectPromise!: Promise<void>;
    act(() => {
      reconnectPromise = result.current.connectGateway();
    });
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
    });
    fake.setSessionModel.mockResolvedValueOnce({
      session_id: "sess-1",
      model: "fresh-after-connect",
      scope: "agent",
    });
    fake.listModels.mockResolvedValueOnce([
      { id: "fresh-after-connect", object: "model", created: 3, owned_by: "anthropic" },
    ]);
    await act(async () => {
      expect(await result.current.switchSessionModel("sess-1", "fresh-after-connect")).toEqual({
        session_id: "sess-1",
        model: "fresh-after-connect",
        scope: "agent",
      });
    });
    await act(async () => {
      slowConnectModels.resolve([
        { id: "stale-boot-model", object: "model", created: 0, owned_by: "legacy" },
      ]);
      await reconnectPromise;
    });
    expect(result.current.selectedModel).toBe("fresh-after-connect");
    expect(result.current.availableModels).toEqual(["fresh-after-connect"]);
  });

  it("loads skills on connect, guards refreshSkills by seq and loading state, clears errors, and resets on disconnect", async () => {
    const fake = createFakeClient("disconnected");
    const initialSkills: SkillsResponse = {
      skills: [{ name: "arxiv-search", description: "Search papers", category: "research" }],
      count: 1,
    };
    fake.listSkills.mockResolvedValueOnce(initialSkills);
    fake.listMemory.mockRejectedValueOnce(new Error("memory unavailable"));

    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );

    // Disconnected returns false without calling client
    await act(async () => {
      expect(await result.current.refreshSkills()).toBe(false);
    });
    expect(fake.listSkills).not.toHaveBeenCalled();

    await act(async () => {
      await result.current.connectGateway();
    });
    expect(result.current.skills).toEqual(initialSkills);
    expect(result.current.skillsLoading).toBe(false);
    expect(result.current.skillsError).toBeNull();
    expect(result.current.usingOfflineCatalog).toBe(true);

    // #1 resolving before #2 while #2 is in flight keeps skillsLoading === true and ignores stale data
    const first = deferred<SkillsResponse>();
    const second = deferred<SkillsResponse>();
    fake.listSkills.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
    let p1!: Promise<boolean>;
    let p2!: Promise<boolean>;
    act(() => {
      p1 = result.current.refreshSkills();
      p2 = result.current.refreshSkills();
    });
    expect(result.current.skillsLoading).toBe(true);
    await act(async () => {
      first.resolve({
        skills: [{ name: "stale-early", description: "", category: null }],
        count: 1,
      });
      expect(await p1).toBe(false);
    });
    expect(result.current.skillsLoading).toBe(true);
    expect(result.current.skills).toEqual(initialSkills);

    const freshSkills: SkillsResponse = {
      skills: [
        { name: "deploy-check", description: "Verify release", category: "ops" },
        { name: "notes", description: "", category: null },
      ],
      count: 2,
    };
    await act(async () => {
      second.resolve(freshSkills);
      expect(await p2).toBe(true);
    });
    expect(result.current.skills).toEqual(freshSkills);
    expect(result.current.skillsLoading).toBe(false);

    // #1 resolving after #2 does not overwrite #2
    const slow = deferred<SkillsResponse>();
    const fast = deferred<SkillsResponse>();
    fake.listSkills.mockReturnValueOnce(slow.promise).mockReturnValueOnce(fast.promise);
    let pSlow!: Promise<boolean>;
    let pFast!: Promise<boolean>;
    act(() => {
      pSlow = result.current.refreshSkills();
      pFast = result.current.refreshSkills();
    });
    const newerSkills: SkillsResponse = {
      skills: [{ name: "newer", description: "Latest", category: null }],
      count: 1,
    };
    await act(async () => {
      fast.resolve(newerSkills);
      expect(await pFast).toBe(true);
    });
    await act(async () => {
      slow.resolve({
        skills: [{ name: "stale-late", description: "", category: null }],
        count: 1,
      });
      expect(await pSlow).toBe(false);
    });
    expect(result.current.skills).toEqual(newerSkills);

    // Error sets skillsError without polluting lastError, and refreshOperations clears it immediately
    fake.listSkills.mockRejectedValueOnce(new GatewayApiError(503, "Skills unavailable"));
    await act(async () => {
      expect(await result.current.refreshSkills()).toBe(false);
    });
    expect(result.current.skillsError).toBe("Skills unavailable");
    expect(result.current.lastError).toBeNull();

    const opsSkills = deferred<SkillsResponse>();
    fake.listSkills.mockReturnValueOnce(opsSkills.promise);
    let opsPromise!: Promise<void>;
    act(() => {
      opsPromise = result.current.refreshOperations();
    });
    expect(result.current.skillsLoading).toBe(true);
    expect(result.current.skillsError).toBeNull();

    // Unexpected disconnect resets skills/loading/error and ignores stale in-flight opsSkills
    act(() => {
      fake.setConnectionState("disconnected");
    });
    expect(result.current.skills).toBeNull();
    expect(result.current.skillsLoading).toBe(false);
    expect(result.current.skillsError).toBeNull();
    await act(async () => {
      opsSkills.resolve({
        skills: [{ name: "ghost-skill", description: "", category: null }],
        count: 1,
      });
      await opsPromise;
    });
    expect(result.current.skills).toBeNull();
  });

  it("handles compactSession and undoSession with refresh, pending/double-click guard, epoch staleness, and narrowed 409 latch", async () => {
    const fake = createFakeClient("connected");
    const sessionMeta: SessionMetadata = {
      id: "sess-1",
      title: "Active",
      platform: "ws",
      provider: "gateway",
      model: "hermes",
      cwd: "/workspace",
      usage: { input_tokens: 10, output_tokens: 5 },
      message_count: 12,
      created_at: "2026-12-17T00:00:00Z",
      updated_at: "2026-12-17T00:01:00Z",
    };
    const compactedMeta: SessionMetadata = { ...sessionMeta, message_count: 4 };
    const compactedMessages: Message[] = [
      { role: "assistant", content: "Summary", created_at: "2026-12-17T00:02:00Z" },
    ];
    fake.listSessions.mockResolvedValue([sessionMeta]);
    fake.getSessionHistory.mockResolvedValue([
      { role: "user", content: "Old", created_at: "2026-12-17T00:00:30Z" },
    ]);

    const { result } = renderHook(() =>
      useGatewayDashboard({ client: fake.client, autoConnect: false }),
    );
    await act(async () => {
      await result.current.refreshSessions();
    });
    expect(result.current.activeSessionId).toBe("sess-1");

    // In-flight compact sets pending state, ignores concurrent double-click, and refreshes list + history
    const pendingCompact = deferred<CompactSessionResponse>();
    fake.compactSession.mockReturnValueOnce(pendingCompact.promise);
    fake.listSessions.mockResolvedValueOnce([compactedMeta]);
    fake.getSessionHistory.mockResolvedValueOnce(compactedMessages);

    let p1!: Promise<CompactSessionResponse | null>;
    let p2!: Promise<UndoSessionResponse | null>;
    act(() => {
      p1 = result.current.compactSession("sess-1");
      p2 = result.current.undoSession("sess-1");
    });
    expect(result.current.sessionActionPending).toBe(true);
    expect(result.current.compactingSessionId).toBe("sess-1");
    expect(result.current.undoingSessionId).toBeNull();
    expect(await p2).toBeNull();
    expect(fake.undoSession).not.toHaveBeenCalled();

    const compactRes: CompactSessionResponse = {
      session_id: "sess-1",
      compressed: true,
      before_messages: 12,
      after_messages: 4,
    };
    await act(async () => {
      pendingCompact.resolve(compactRes);
      expect(await p1).toEqual(compactRes);
    });
    expect(result.current.sessionActionPending).toBe(false);
    expect(result.current.compactingSessionId).toBeNull();
    expect(result.current.sessions).toEqual([compactedMeta]);
    expect(result.current.messages).toEqual(compactedMessages);
    expect(result.current.lastError).toBeNull();

    // Undo preserves returned result even when post-action refresh fails
    const undoRes: UndoSessionResponse = { session_id: "sess-1", restored: true, turn: 3 };
    fake.undoSession.mockResolvedValueOnce(undoRes);
    fake.listSessions.mockRejectedValueOnce(new Error("transient list failure"));
    fake.getSessionHistory.mockRejectedValueOnce(new Error("transient history failure"));
    await act(async () => {
      expect(await result.current.undoSession("sess-1")).toEqual(undoRes);
    });
    expect(result.current.lastError).toBeNull();
    expect(result.current.sessions).toEqual([compactedMeta]);
    expect(result.current.messages).toEqual(compactedMessages);

    // Non-lock 409 busy/cancelled and 400/404/429/503 surface lastError without latching managedLocked
    for (const [status, msg] of [
      [409, "Session is busy or changed concurrently"],
      [409, "Session compaction cancelled"],
      [409, "Session is busy"],
      [400, "Session compaction is unavailable"],
      [404, "Checkpoint or session not found"],
      [429, "Too many concurrent turns"],
      [503, "Gateway is shutting down"],
    ] as const) {
      fake.compactSession.mockRejectedValueOnce(new GatewayApiError(status, msg));
      await act(async () => {
        expect(await result.current.compactSession("sess-1")).toBeNull();
      });
      expect(result.current.lastError).toBe(msg);
      expect(result.current.managedLocked).toBe(false);
    }

    // Managed-lock 409 latches managedLocked
    fake.undoSession.mockRejectedValueOnce(
      new GatewayApiError(409, "installation is managed; write refused"),
    );
    await act(async () => {
      expect(await result.current.undoSession("sess-1")).toBeNull();
    });
    expect(result.current.managedLocked).toBe(true);
    expect(result.current.managedLockMessage).toBe("installation is managed; write refused");
    expect(result.current.lastError).toBe("installation is managed; write refused");

    // Unexpected disconnect resets pending flags and ignores stale in-flight resolution/rejection
    const staleUndo = deferred<UndoSessionResponse>();
    fake.undoSession.mockReturnValueOnce(staleUndo.promise);
    let stalePromise!: Promise<UndoSessionResponse | null>;
    act(() => {
      stalePromise = result.current.undoSession("sess-1");
    });
    expect(result.current.sessionActionPending).toBe(true);
    expect(result.current.undoingSessionId).toBe("sess-1");

    act(() => {
      fake.setConnectionState("disconnected");
    });
    expect(result.current.sessionActionPending).toBe(false);
    expect(result.current.undoingSessionId).toBeNull();
    expect(result.current.managedLocked).toBe(false);

    fake.listSessions.mockResolvedValueOnce([{ ...compactedMeta, title: "Ghost" }]);
    await act(async () => {
      staleUndo.resolve({ session_id: "sess-1", restored: true, turn: 99 });
      expect(await stalePromise).toBeNull();
    });
    expect(result.current.sessions).toEqual([compactedMeta]);

    // While disconnected, actions are no-ops
    const callsBefore = fake.compactSession.mock.calls.length;
    await act(async () => {
      expect(await result.current.compactSession("sess-1")).toBeNull();
    });
    expect(fake.compactSession).toHaveBeenCalledTimes(callsBefore);
  });
});
