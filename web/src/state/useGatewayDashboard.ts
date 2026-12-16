import { useCallback, useEffect, useRef, useState } from "react";
import {
  clearSessionBearerToken,
  HermesGatewayClient,
  normalizeGatewayBaseUrl,
  normalizeRiskTier,
  readSessionBearerToken,
  readStoredGatewayUrl,
  writeSessionBearerToken,
  writeStoredGatewayUrl,
} from "@/api/gatewayClient";
import type {
  ApprovalChoice,
  ConnectionState,
  CronJobRecord,
  GatewayEventNotification,
  HealthResponse,
  KanbanCardItem,
  LiveToolRun,
  MemoryEntry,
  Message,
  PendingApproval,
  SessionMetadata,
  SkillDescriptor,
  SubagentStatus,
  ToolDescriptor,
} from "@/api/types";
import {
  DEFAULT_KANBAN_PREVIEW,
  DEFAULT_MEMORY_PREVIEW,
  DEFAULT_SKILL_CATALOG,
  DEFAULT_TOOL_CATALOG,
} from "./offlineCatalog";

export type ChatTransportMode = "ws" | "sse" | "http";

export interface DashboardOptions {
  client?: HermesGatewayClient;
  autoConnect?: boolean;
}

export interface GatewayDashboardState {
  gatewayUrl: string;
  bearerToken: string;
  persistTokenInSession: boolean;
  connectionState: ConnectionState;
  activeWsUrl: string;
  health: HealthResponse | null;
  latencyMs: number | null;
  lastError: string | null;

  sessions: SessionMetadata[];
  activeSessionId: string | null;
  messages: Message[];
  loadingSessions: boolean;
  loadingHistory: boolean;

  transportMode: ChatTransportMode;
  selectedModel: string;
  availableModels: string[];
  isTurnRunning: boolean;
  streamText: string;
  streamReasoning: string;
  liveTools: LiveToolRun[];
  subagents: SubagentStatus[];
  statusBanner: { level: string; message: string } | null;
  pendingApproval: PendingApproval | null;
  pendingApprovalCount: number;
  respondingApproval: boolean;

  cronJobs: CronJobRecord[];
  tools: ToolDescriptor[];
  skills: SkillDescriptor[];
  memory: MemoryEntry[];
  kanban: KanbanCardItem[];
  usingOfflineCatalog: boolean;

  setTransportMode: (mode: ChatTransportMode) => void;
  setSelectedModel: (model: string) => void;
  updateConnectionSettings: (
    nextUrl: string,
    nextToken: string,
    persistInSession: boolean,
  ) => Promise<void>;
  clearBearerToken: () => void;
  connectGateway: () => Promise<void>;
  disconnectGateway: () => void;
  pingHealth: () => Promise<void>;
  refreshSessions: () => Promise<void>;
  refreshOperations: () => Promise<void>;
  createSession: (model?: string) => Promise<SessionMetadata | null>;
  selectSession: (sessionId: string) => Promise<void>;
  sendMessage: (prompt: string) => Promise<void>;
  steerTurn: (instruction: string) => Promise<void>;
  cancelTurn: () => Promise<void>;
  respondApproval: (callId: string, choice: ApprovalChoice, sessionId?: string) => Promise<void>;
  dismissError: () => void;
}

function isSameApproval(item: PendingApproval, sessionId: string, callId: string): boolean {
  return item.sessionId === sessionId && item.callId === callId;
}

export function useGatewayDashboard(options: DashboardOptions = {}): GatewayDashboardState {
  const initialUrl = options.client ? options.client.baseUrl : readStoredGatewayUrl();
  const initialToken = readSessionBearerToken();

  const clientRef = useRef<HermesGatewayClient | null>(options.client ?? null);
  if (!clientRef.current) {
    clientRef.current = new HermesGatewayClient({
      baseUrl: initialUrl,
      bearerToken: initialToken,
    });
  }
  const abortControllerRef = useRef<AbortController | null>(null);

  const [gatewayUrl, setGatewayUrl] = useState(initialUrl);
  const [bearerToken, setBearerToken] = useState(initialToken);
  const [persistTokenInSession, setPersistTokenInSession] = useState(true);
  const [connectionState, setConnectionState] = useState<ConnectionState>(
    clientRef.current.connectionState,
  );
  const [activeWsUrl, setActiveWsUrl] = useState(clientRef.current.activeWebSocketUrl);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [lastError, setLastError] = useState<string | null>(null);

  const [sessions, setSessions] = useState<SessionMetadata[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [loadingSessions, setLoadingSessions] = useState(false);
  const [loadingHistory, setLoadingHistory] = useState(false);

  const [transportMode, setTransportMode] = useState<ChatTransportMode>("ws");
  const [selectedModel, setSelectedModel] = useState("hermes");
  const [availableModels, setAvailableModels] = useState<string[]>(["hermes"]);
  const [isTurnRunning, setIsTurnRunning] = useState(false);
  const [streamText, setStreamText] = useState("");
  const [streamReasoning, setStreamReasoning] = useState("");
  const [liveTools, setLiveTools] = useState<LiveToolRun[]>([]);
  const [subagents, setSubagents] = useState<SubagentStatus[]>([]);
  const [statusBanner, setStatusBanner] = useState<{ level: string; message: string } | null>(null);
  const [pendingApprovals, setPendingApprovals] = useState<PendingApproval[]>([]);
  const [respondingApproval, setRespondingApproval] = useState(false);

  const [cronJobs, setCronJobs] = useState<CronJobRecord[]>([]);
  const [tools, setTools] = useState<ToolDescriptor[]>(DEFAULT_TOOL_CATALOG);
  const [skills, setSkills] = useState<SkillDescriptor[]>(DEFAULT_SKILL_CATALOG);
  const [memory, setMemory] = useState<MemoryEntry[]>(DEFAULT_MEMORY_PREVIEW);
  const [kanban, setKanban] = useState<KanbanCardItem[]>(DEFAULT_KANBAN_PREVIEW);
  const [usingOfflineCatalog, setUsingOfflineCatalog] = useState(true);

  const gatewayUrlRef = useRef(gatewayUrl);
  gatewayUrlRef.current = gatewayUrl;

  const bearerTokenRef = useRef(bearerToken);
  bearerTokenRef.current = bearerToken;

  const activeSessionRef = useRef<string | null>(activeSessionId);
  activeSessionRef.current = activeSessionId;

  const streamReasoningRef = useRef(streamReasoning);
  streamReasoningRef.current = streamReasoning;

  const pendingApprovalsRef = useRef<PendingApproval[]>(pendingApprovals);
  pendingApprovalsRef.current = pendingApprovals;

  const inFlightApprovalKeysRef = useRef(new Set<string>());
  const sessionRequestSeqRef = useRef(0);
  const turnRequestSeqRef = useRef(0);

  const pendingApproval = pendingApprovals[0] ?? null;
  const pendingApprovalCount = pendingApprovals.length;

  const updatePendingApprovals = useCallback(
    (updater: (prev: PendingApproval[]) => PendingApproval[]) => {
      const next = updater(pendingApprovalsRef.current);
      pendingApprovalsRef.current = next;
      setPendingApprovals(next);
    },
    [],
  );

  const refreshSessions = useCallback(async () => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      return;
    }
    setLoadingSessions(true);
    try {
      const list = await client.listSessions({ limit: 50, offset: 0 });
      setSessions(list);
      if (!activeSessionRef.current && list[0]) {
        const firstId = list[0].id;
        sessionRequestSeqRef.current += 1;
        const requestSeq = sessionRequestSeqRef.current;
        setLoadingHistory(false);
        activeSessionRef.current = firstId;
        setActiveSessionId(firstId);
        const history = await client.getSessionHistory(firstId);
        if (sessionRequestSeqRef.current === requestSeq && activeSessionRef.current === firstId) {
          setMessages(history);
        }
      }
    } catch (error) {
      setLastError(error instanceof Error ? error.message : "Failed to load sessions");
    } finally {
      setLoadingSessions(false);
    }
  }, []);

  const refreshOperations = useCallback(async () => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      setUsingOfflineCatalog(true);
      return;
    }
    try {
      const [jobs, remoteTools, remoteSkills, remoteMemory, remoteKanban] = await Promise.all([
        client.listCronJobs().catch(() => [] as CronJobRecord[]),
        client.listToolsOptional(),
        client.listSkillsOptional(),
        client.listMemoryOptional(),
        client.listKanbanOptional(),
      ]);
      setCronJobs(jobs);
      setTools(remoteTools ?? DEFAULT_TOOL_CATALOG);
      setSkills(remoteSkills ?? DEFAULT_SKILL_CATALOG);
      setMemory(remoteMemory ?? DEFAULT_MEMORY_PREVIEW);
      setKanban(remoteKanban ?? DEFAULT_KANBAN_PREVIEW);
      setUsingOfflineCatalog(
        remoteTools === null &&
          remoteSkills === null &&
          remoteMemory === null &&
          remoteKanban === null,
      );
    } catch (error) {
      setLastError(error instanceof Error ? error.message : "Failed to inspect gateway operations");
    }
  }, []);

  const handleGatewayEvent = useCallback(
    (notification: GatewayEventNotification) => {
      const { event, sessionId } = notification;
      const eventSessionId = sessionId || ("session_id" in event ? event.session_id : "");

      if (event.type === "approval_requested") {
        const resolvedSessionId = eventSessionId || activeSessionRef.current || "";
        const nextApproval: PendingApproval = {
          callId: event.call_id,
          sessionId: resolvedSessionId,
          tool: event.tool,
          commandPreview: event.command_preview,
          risk: normalizeRiskTier(event.risk),
          reason: event.reason,
        };
        updatePendingApprovals((prev) => {
          if (
            prev.some((item) => isSameApproval(item, nextApproval.sessionId, nextApproval.callId))
          ) {
            return prev;
          }
          return [...prev, nextApproval];
        });
        return;
      }

      if ((event.type === "turn_completed" || event.type === "turn_failed") && eventSessionId) {
        updatePendingApprovals((prev) => prev.filter((item) => item.sessionId !== eventSessionId));
      }

      const filterSessionId = event.type === "session_switched" ? sessionId : eventSessionId;
      if (filterSessionId && filterSessionId !== activeSessionRef.current) {
        return;
      }

      switch (event.type) {
        case "turn_started":
          setIsTurnRunning(true);
          setStatusBanner({ level: "info", message: `Turn ${event.turn} started.` });
          break;
        case "text_delta":
          setStreamText((prev) => prev + event.delta);
          break;
        case "reasoning_delta":
          setStreamReasoning((prev) => prev + event.delta);
          break;
        case "tool_started":
          setLiveTools((prev) => [
            ...prev.filter((item) => item.callId !== event.call_id),
            {
              callId: event.call_id,
              name: event.name,
              summary: event.summary,
              status: "running",
            },
          ]);
          break;
        case "tool_completed":
          setLiveTools((prev) => {
            const exists = prev.some((item) => item.callId === event.call_id);
            const updated: LiveToolRun = {
              callId: event.call_id,
              name: event.name,
              summary: prev.find((item) => item.callId === event.call_id)?.summary ?? "",
              status: event.ok ? "succeeded" : "failed",
              durationMs: event.duration_ms,
              preview: event.preview,
            };
            if (!exists) {
              return [...prev, updated];
            }
            return prev.map((item) => (item.callId === event.call_id ? updated : item));
          });
          break;
        case "subagent_updated":
          setSubagents((prev) => {
            const next: SubagentStatus = {
              childId: event.child_id,
              label: event.label,
              state: event.state,
            };
            const exists = prev.some((item) => item.childId === event.child_id);
            return exists
              ? prev.map((item) => (item.childId === event.child_id ? next : item))
              : [...prev, next];
          });
          break;
        case "context_compressed":
          setStatusBanner({
            level: "info",
            message: `Context compacted (${event.before_messages} → ${event.after_messages} messages).`,
          });
          break;
        case "status":
          setStatusBanner({ level: event.level, message: event.message });
          break;
        case "session_switched":
          sessionRequestSeqRef.current += 1;
          turnRequestSeqRef.current += 1;
          activeSessionRef.current = event.session_id;
          setActiveSessionId(event.session_id);
          setIsTurnRunning(false);
          setLoadingHistory(false);
          setStreamText("");
          setStreamReasoning("");
          setLiveTools([]);
          setStatusBanner({ level: "info", message: `Switched to session “${event.title}”.` });
          break;
        case "turn_completed":
          if (!eventSessionId && activeSessionRef.current) {
            const activeId = activeSessionRef.current;
            updatePendingApprovals((prev) => prev.filter((item) => item.sessionId !== activeId));
          }
          setIsTurnRunning(false);
          setStreamText("");
          setStreamReasoning("");
          setMessages((prev) => [
            ...prev,
            {
              role: "assistant",
              content: event.final_response,
              reasoning: streamReasoningRef.current || null,
              created_at: new Date().toISOString(),
            },
          ]);
          setStatusBanner(null);
          break;
        case "turn_failed":
          if (!eventSessionId && activeSessionRef.current) {
            const activeId = activeSessionRef.current;
            updatePendingApprovals((prev) => prev.filter((item) => item.sessionId !== activeId));
          }
          setIsTurnRunning(false);
          setStatusBanner({ level: "error", message: event.error });
          setLastError(event.error);
          break;
      }
    },
    [updatePendingApprovals],
  );

  useEffect(() => {
    const client = clientRef.current;
    if (!client) {
      return;
    }
    const offEvent = client.onEvent(handleGatewayEvent);
    const offState = client.onStateChange((next) => {
      setConnectionState(next);
      setActiveWsUrl(client.activeWebSocketUrl);
    });
    return () => {
      offEvent();
      offState();
    };
  }, [handleGatewayEvent]);

  const pingHealth = useCallback(async () => {
    const client = clientRef.current;
    if (!client) {
      return;
    }
    try {
      const result = await client.getHealth();
      setHealth(result.health);
      setLatencyMs(result.latencyMs);
      setLastError(null);
    } catch (error) {
      setHealth(null);
      setLatencyMs(null);
      setLastError(error instanceof Error ? error.message : "Gateway health check failed");
    }
  }, []);

  const connectGateway = useCallback(async () => {
    const client = clientRef.current;
    if (!client) {
      return;
    }
    setLastError(null);
    try {
      const result = await client.getHealth();
      setHealth(result.health);
      setLatencyMs(result.latencyMs);
    } catch {
      // Allow WebSocket attempt even when HTTP health fails or CORS blocks /healthz.
    }

    try {
      await client.connect();
      setActiveWsUrl(client.activeWebSocketUrl);
      const rpcHealth = await client.rpcHealth();
      setHealth(rpcHealth);
      const models = await client.listModels().catch(() => []);
      if (models.length > 0) {
        const ids = models.map((entry) => entry.id).filter(Boolean);
        if (ids.length > 0) {
          setAvailableModels(ids);
          setSelectedModel((prev) => (ids.includes(prev) ? prev : (ids[0] ?? "hermes")));
        }
      }
      await Promise.all([refreshSessions(), refreshOperations()]);
    } catch (error) {
      setLastError(
        error instanceof Error ? error.message : "Unable to connect to Hermes gateway WebSocket",
      );
    }
  }, [refreshOperations, refreshSessions]);

  const disconnectGateway = useCallback(() => {
    sessionRequestSeqRef.current += 1;
    turnRequestSeqRef.current += 1;
    abortControllerRef.current?.abort();
    clientRef.current?.disconnect();
    setIsTurnRunning(false);
    setLoadingHistory(false);
    setStreamText("");
    setStreamReasoning("");
    setLiveTools([]);
    updatePendingApprovals(() => []);
  }, [updatePendingApprovals]);

  useEffect(() => {
    if (options.autoConnect !== false) {
      void connectGateway();
    }
    return () => {
      abortControllerRef.current?.abort();
      if (!options.client) {
        clientRef.current?.disconnect();
      }
    };
  }, [connectGateway, options.autoConnect, options.client]);

  const updateConnectionSettings = useCallback(
    async (nextUrl: string, nextToken: string, persistInSession: boolean) => {
      let normalized: string;
      try {
        normalized = normalizeGatewayBaseUrl(nextUrl);
      } catch (error) {
        const message = error instanceof Error ? error.message : "Invalid gateway URL";
        setLastError(message);
        setStatusBanner({ level: "error", message });
        return;
      }
      const previousUrl = gatewayUrlRef.current;
      const previousToken = bearerTokenRef.current.trim();
      const trimmedToken = nextToken.trim();
      let originChanged = false;
      try {
        originChanged = new URL(normalized).origin !== new URL(previousUrl).origin;
      } catch {
        originChanged = normalized !== previousUrl;
      }
      const clearedForOriginChange =
        originChanged && trimmedToken.length > 0 && trimmedToken === previousToken;
      const effectiveToken = clearedForOriginChange ? "" : trimmedToken;

      gatewayUrlRef.current = normalized;
      bearerTokenRef.current = effectiveToken;
      setGatewayUrl(normalized);
      setBearerToken(effectiveToken);
      setPersistTokenInSession(persistInSession);
      writeStoredGatewayUrl(normalized);
      writeSessionBearerToken(effectiveToken, persistInSession);
      clientRef.current?.configure({ baseUrl: normalized, bearerToken: effectiveToken });
      if (clearedForOriginChange) {
        setStatusBanner({
          level: "warn",
          message:
            "Gateway origin changed; cleared the saved bearer token. Re-enter a token for the new gateway if required.",
        });
      }
      await connectGateway();
    },
    [connectGateway],
  );

  const clearBearerToken = useCallback(() => {
    bearerTokenRef.current = "";
    setBearerToken("");
    clearSessionBearerToken();
    clientRef.current?.configure({ bearerToken: "" });
  }, []);

  const selectSession = useCallback(async (sessionId: string) => {
    sessionRequestSeqRef.current += 1;
    const requestSeq = sessionRequestSeqRef.current;
    turnRequestSeqRef.current += 1;
    activeSessionRef.current = sessionId;
    setActiveSessionId(sessionId);
    setStreamText("");
    setStreamReasoning("");
    setLiveTools([]);
    setIsTurnRunning(false);
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      setLoadingHistory(false);
      return;
    }
    setLoadingHistory(true);
    try {
      const history = await client.getSessionHistory(sessionId);
      if (sessionRequestSeqRef.current !== requestSeq || activeSessionRef.current !== sessionId) {
        return;
      }
      setMessages(history);
      setLastError(null);
    } catch (error) {
      if (sessionRequestSeqRef.current !== requestSeq || activeSessionRef.current !== sessionId) {
        return;
      }
      setLastError(error instanceof Error ? error.message : "Failed to load session history");
    } finally {
      if (sessionRequestSeqRef.current === requestSeq) {
        setLoadingHistory(false);
      }
    }
  }, []);

  const createSession = useCallback(
    async (model?: string): Promise<SessionMetadata | null> => {
      const client = clientRef.current;
      const targetModel = model ?? selectedModel;
      if (client?.connectionState !== "connected") {
        const localSession: SessionMetadata = {
          id: `local-${Date.now()}`,
          title: "Local Draft Session",
          platform: "web",
          provider: "gateway",
          model: targetModel,
          cwd: "/",
          usage: { input_tokens: 0, output_tokens: 0 },
          message_count: 0,
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
        };
        sessionRequestSeqRef.current += 1;
        turnRequestSeqRef.current += 1;
        activeSessionRef.current = localSession.id;
        setSessions((prev) => [localSession, ...prev]);
        setActiveSessionId(localSession.id);
        setIsTurnRunning(false);
        setLoadingHistory(false);
        setStreamText("");
        setStreamReasoning("");
        setLiveTools([]);
        setMessages([]);
        return localSession;
      }

      sessionRequestSeqRef.current += 1;
      const sessionSeq = sessionRequestSeqRef.current;
      turnRequestSeqRef.current += 1;
      setIsTurnRunning(false);
      setLoadingHistory(false);
      setStreamText("");
      setStreamReasoning("");
      setLiveTools([]);
      try {
        const created = await client.createSession({ model: targetModel });
        if (sessionRequestSeqRef.current !== sessionSeq) {
          return null;
        }
        turnRequestSeqRef.current += 1;
        activeSessionRef.current = created.id;
        setSessions((prev) => [created, ...prev.filter((item) => item.id !== created.id)]);
        setActiveSessionId(created.id);
        setIsTurnRunning(false);
        setLoadingHistory(false);
        setStreamText("");
        setStreamReasoning("");
        setLiveTools([]);
        const history = await client.getSessionHistory(created.id).catch(() => [] as Message[]);
        if (
          sessionRequestSeqRef.current === sessionSeq &&
          activeSessionRef.current === created.id
        ) {
          setMessages(history);
          setLastError(null);
        }
        return created;
      } catch (error) {
        if (sessionRequestSeqRef.current === sessionSeq) {
          setLastError(error instanceof Error ? error.message : "Failed to create session");
        }
        return null;
      }
    },
    [selectedModel],
  );

  const steerTurn = useCallback(async (instruction: string) => {
    const trimmed = instruction.trim();
    const sessionId = activeSessionRef.current;
    const client = clientRef.current;
    if (!trimmed || !sessionId || !client) {
      return;
    }
    try {
      const res = await client.steerTurn(sessionId, trimmed);
      if (res.queued) {
        setStatusBanner({ level: "info", message: `Steering queued: “${trimmed}”` });
      }
    } catch (error) {
      setLastError(error instanceof Error ? error.message : "Failed to queue steering guidance");
    }
  }, []);

  const cancelTurn = useCallback(async () => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    const sessionId = activeSessionRef.current;
    const client = clientRef.current;
    if (sessionId && client && client.connectionState === "connected") {
      try {
        await client.cancelTurn(sessionId);
        setStatusBanner({ level: "warn", message: "Cancellation requested for active turn." });
      } catch (error) {
        setLastError(error instanceof Error ? error.message : "Failed to cancel active turn");
      }
    }
    setIsTurnRunning(false);
    if (sessionId) {
      updatePendingApprovals((prev) => prev.filter((item) => item.sessionId !== sessionId));
    }
  }, [updatePendingApprovals]);

  const respondApproval = useCallback(
    async (callId: string, choice: ApprovalChoice, sessionId?: string) => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        const message = "Cannot submit approval decision while gateway is disconnected.";
        setLastError(message);
        setStatusBanner({ level: "error", message });
        return;
      }
      const queue = pendingApprovalsRef.current;
      const request =
        sessionId !== undefined
          ? queue.find((item) => isSameApproval(item, sessionId, callId))
          : queue[0]?.callId === callId
            ? queue[0]
            : queue.find((item) => item.callId === callId);
      if (!request) {
        return;
      }
      const approvalKey = `${request.sessionId}\0${request.callId}`;
      if (inFlightApprovalKeysRef.current.has(approvalKey)) {
        return;
      }
      inFlightApprovalKeysRef.current.add(approvalKey);
      setRespondingApproval(true);
      try {
        const res = await client.respondApproval(
          request.callId,
          choice,
          request.sessionId || undefined,
        );
        updatePendingApprovals((prev) =>
          prev.filter((item) => !isSameApproval(item, request.sessionId, request.callId)),
        );
        if (!res.accepted) {
          setStatusBanner({
            level: "warn",
            message: "Approval decision was not accepted (request expired or already resolved).",
          });
          return;
        }
        const label =
          choice === "approve_once"
            ? "Approved once"
            : choice === "approve_session"
              ? "Approved for session"
              : "Denied";
        setStatusBanner({
          level: choice === "deny" ? "warn" : "info",
          message: `Approval decision sent: ${label}.`,
        });
      } catch (error) {
        const message =
          error instanceof Error ? error.message : "Failed to submit approval response";
        setLastError(message);
        setStatusBanner({ level: "error", message });
      } finally {
        inFlightApprovalKeysRef.current.delete(approvalKey);
        setRespondingApproval(inFlightApprovalKeysRef.current.size > 0);
      }
    },
    [updatePendingApprovals],
  );

  const sendMessage = useCallback(
    async (rawPrompt: string) => {
      const prompt = rawPrompt.trim();
      const client = clientRef.current;
      if (!prompt || !client) {
        return;
      }

      if (isTurnRunning) {
        if (prompt === "/stop" || prompt === "/cancel") {
          await cancelTurn();
          return;
        }
        const steerText = prompt.startsWith("/steer ") ? prompt.slice(7).trim() : prompt;
        await steerTurn(steerText);
        return;
      }

      setLastError(null);
      let targetSessionId = activeSessionRef.current;

      if (!targetSessionId) {
        const created = await createSession(selectedModel);
        targetSessionId = created?.id ?? `web-${Date.now()}`;
        if (activeSessionRef.current && activeSessionRef.current !== targetSessionId) {
          return;
        }
        activeSessionRef.current = targetSessionId;
      }

      turnRequestSeqRef.current += 1;
      const turnSeq = turnRequestSeqRef.current;
      const isCurrentTurn = (): boolean =>
        turnRequestSeqRef.current === turnSeq && activeSessionRef.current === targetSessionId;

      const userMessage: Message = {
        role: "user",
        content: prompt,
        created_at: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, userMessage]);
      setStreamText("");
      setStreamReasoning("");
      setLiveTools([]);
      setSubagents([]);
      setIsTurnRunning(true);

      let controller: AbortController | null = null;
      try {
        if (transportMode === "ws") {
          if (client.connectionState !== "connected") {
            throw new Error(
              "Gateway WebSocket is offline. Connect in Settings or switch chat transport to HTTP SSE.",
            );
          }
          const result = await client.sendTurn(targetSessionId, prompt);
          if (isCurrentTurn()) {
            setIsTurnRunning(false);
            setMessages((prev) => {
              const last = prev[prev.length - 1];
              if (last?.role === "assistant" && last.content === result.response) {
                return prev;
              }
              return [
                ...prev,
                {
                  role: "assistant",
                  content: result.response,
                  created_at: new Date().toISOString(),
                },
              ];
            });
            setStreamText("");
            setStreamReasoning("");
          }
          await refreshSessions();
          return;
        }

        controller = new AbortController();
        abortControllerRef.current = controller;
        const transcript = [...messages, userMessage].map((item) => ({
          role: item.role,
          content: item.content,
        }));

        if (transportMode === "sse") {
          const finalContent = await client.streamChatCompletions(
            { model: selectedModel, messages: transcript, stream: true },
            {
              onDelta: (delta) => {
                if (isCurrentTurn()) {
                  setStreamText((prev) => prev + delta);
                }
              },
            },
            { sessionId: targetSessionId, signal: controller.signal },
          );
          if (isCurrentTurn()) {
            setMessages((prev) => [
              ...prev,
              {
                role: "assistant",
                content: finalContent,
                created_at: new Date().toISOString(),
              },
            ]);
            setStreamText("");
          }
        } else {
          const response = await client.chatCompletions(
            { model: selectedModel, messages: transcript, stream: false },
            { sessionId: targetSessionId, signal: controller.signal },
          );
          const reply = response.choices[0]?.message.content ?? "";
          if (isCurrentTurn()) {
            setMessages((prev) => [
              ...prev,
              {
                role: "assistant",
                content: reply,
                created_at: new Date().toISOString(),
              },
            ]);
          }
        }
      } catch (error) {
        if (isCurrentTurn() && !(error instanceof DOMException && error.name === "AbortError")) {
          const message = error instanceof Error ? error.message : "Turn execution failed";
          setLastError(message);
          setStatusBanner({ level: "error", message });
        }
      } finally {
        if (controller && abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        if (isCurrentTurn()) {
          setIsTurnRunning(false);
        }
      }
    },
    [
      cancelTurn,
      createSession,
      isTurnRunning,
      messages,
      refreshSessions,
      selectedModel,
      steerTurn,
      transportMode,
    ],
  );

  return {
    gatewayUrl,
    bearerToken,
    persistTokenInSession,
    connectionState,
    activeWsUrl,
    health,
    latencyMs,
    lastError,
    sessions,
    activeSessionId,
    messages,
    loadingSessions,
    loadingHistory,
    transportMode,
    selectedModel,
    availableModels,
    isTurnRunning,
    streamText,
    streamReasoning,
    liveTools,
    subagents,
    statusBanner,
    pendingApproval,
    pendingApprovalCount,
    respondingApproval,
    cronJobs,
    tools,
    skills,
    memory,
    kanban,
    usingOfflineCatalog,
    setTransportMode,
    setSelectedModel,
    updateConnectionSettings,
    clearBearerToken,
    connectGateway,
    disconnectGateway,
    pingHealth,
    refreshSessions,
    refreshOperations,
    createSession,
    selectSession,
    sendMessage,
    steerTurn,
    cancelTurn,
    respondApproval,
    dismissError: () => setLastError(null),
  };
}
