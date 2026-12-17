import { useCallback, useEffect, useRef, useState } from "react";
import {
  clearSessionBearerToken,
  GatewayApiError,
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
  HealthResponse,
  JobToggleResponse,
  KanbanCardItem,
  LiveToolRun,
  MemoryEntry,
  MemoryScope,
  Message,
  PairingStatusResponse,
  PendingApproval,
  SessionMetadata,
  SetSessionModelResponse,
  SkillsResponse,
  SubagentStatus,
  ToolDescriptor,
  ToolsetsResponse,
  UndoSessionResponse,
  UpsertMemoryRequest,
} from "@/api/types";
import {
  DEFAULT_KANBAN_PREVIEW,
  DEFAULT_MEMORY_PREVIEW,
  DEFAULT_TOOL_CATALOG,
} from "./offlineCatalog";

export type ChatTransportMode = "ws" | "sse" | "http";

export interface CreateJobInput extends CreateJobRequest {
  enabled?: boolean;
}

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
  compactingSessionId: string | null;
  undoingSessionId: string | null;
  sessionActionPending: boolean;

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
  toolsets: ToolsetsResponse | null;
  toolsetsLoading: boolean;
  toolsetsError: string | null;
  skills: SkillsResponse | null;
  skillsLoading: boolean;
  skillsError: string | null;
  memory: MemoryEntry[];
  memoryDisabled: boolean;
  kanban: KanbanCardItem[];
  gatewayStatus: GatewayStatusResponse | null;
  gatewayConfig: GatewayConfigResponse | null;
  pairingStatus: PairingStatusResponse | null;
  usingOfflineCatalog: boolean;
  managedLocked: boolean;
  managedLockMessage: string | null;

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
  refreshToolsets: () => Promise<boolean>;
  refreshSkills: () => Promise<boolean>;
  refreshMemory: (scope?: MemoryScope, limit?: number) => Promise<void>;
  searchMemory: (query: string, scope?: MemoryScope, limit?: number) => Promise<boolean>;
  createSession: (model?: string) => Promise<SessionMetadata | null>;
  selectSession: (sessionId: string) => Promise<void>;
  switchSessionModel: (sessionId: string, model: string) => Promise<SetSessionModelResponse | null>;
  compactSession: (sessionId: string) => Promise<CompactSessionResponse | null>;
  undoSession: (sessionId: string) => Promise<UndoSessionResponse | null>;
  forkSession: (sessionId: string, body?: ForkSessionRequest) => Promise<SessionMetadata | null>;
  deleteSession: (sessionId: string) => Promise<boolean>;
  createJob: (input: CreateJobInput) => Promise<CronJobRecord | null>;
  deleteJob: (id: string) => Promise<boolean>;
  pauseJob: (id: string) => Promise<JobToggleResponse | null>;
  resumeJob: (id: string) => Promise<JobToggleResponse | null>;
  runJob: (id: string) => Promise<CronRunRecord | null>;
  getJobRuns: (id: string, limit?: number) => Promise<CronRunRecord[]>;
  upsertMemory: (body: UpsertMemoryRequest) => Promise<DashboardMemoryEntry | null>;
  deleteMemory: (scope: MemoryScope, key: string) => Promise<boolean>;
  sendMessage: (prompt: string) => Promise<void>;
  steerTurn: (instruction: string) => Promise<void>;
  cancelTurn: () => Promise<void>;
  respondApproval: (callId: string, choice: ApprovalChoice, sessionId?: string) => Promise<void>;
  dismissError: () => void;
}

function toMemoryEntry(entry: DashboardMemoryEntry): MemoryEntry {
  return {
    id: entry.id,
    scope: entry.scope,
    key: entry.key,
    summary: entry.content,
    content: entry.content,
    tags: entry.tags,
    updatedAt: entry.updated_at,
  };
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
  const [compactingSessionId, setCompactingSessionId] = useState<string | null>(null);
  const [undoingSessionId, setUndoingSessionId] = useState<string | null>(null);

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
  const [toolsets, setToolsets] = useState<ToolsetsResponse | null>(null);
  const [toolsetsLoading, setToolsetsLoading] = useState(false);
  const [toolsetsError, setToolsetsError] = useState<string | null>(null);
  const [skills, setSkills] = useState<SkillsResponse | null>(null);
  const [skillsLoading, setSkillsLoading] = useState(false);
  const [skillsError, setSkillsError] = useState<string | null>(null);
  const [memory, setMemory] = useState<MemoryEntry[]>(DEFAULT_MEMORY_PREVIEW);
  const [memoryDisabled, setMemoryDisabled] = useState(false);
  const [kanban, setKanban] = useState<KanbanCardItem[]>(DEFAULT_KANBAN_PREVIEW);
  const [gatewayStatus, setGatewayStatus] = useState<GatewayStatusResponse | null>(null);
  const [gatewayConfig, setGatewayConfig] = useState<GatewayConfigResponse | null>(null);
  const [pairingStatus, setPairingStatus] = useState<PairingStatusResponse | null>(null);
  const [usingOfflineCatalog, setUsingOfflineCatalog] = useState(true);
  const [managedLocked, setManagedLocked] = useState(false);
  const [managedLockMessage, setManagedLockMessage] = useState<string | null>(null);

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
  const connectionEpochRef = useRef(0);
  const prevConnectionStateRef = useRef<ConnectionState>(clientRef.current.connectionState);
  const sessionRequestSeqRef = useRef(0);
  const turnRequestSeqRef = useRef(0);
  const operationsRequestSeqRef = useRef(0);
  const memoryRequestSeqRef = useRef(0);
  const toolsetsSeqRef = useRef(0);
  const skillsSeqRef = useRef(0);
  const modelSwitchSeqRef = useRef(0);
  const modelsSeqRef = useRef(0);
  const sessionActionSeqRef = useRef(0);
  const sessionActionPendingRef = useRef(false);

  const pendingApproval = pendingApprovals[0] ?? null;
  const pendingApprovalCount = pendingApprovals.length;
  const sessionActionPending = compactingSessionId !== null || undoingSessionId !== null;

  const resetLiveAdminState = useCallback(() => {
    setManagedLocked(false);
    setManagedLockMessage(null);
    setMemoryDisabled(false);
    setGatewayStatus(null);
    setGatewayConfig(null);
    setPairingStatus(null);
    setToolsets(null);
    setToolsetsLoading(false);
    setToolsetsError(null);
    setSkills(null);
    setSkillsLoading(false);
    setSkillsError(null);
    sessionActionPendingRef.current = false;
    setCompactingSessionId(null);
    setUndoingSessionId(null);
  }, []);

  const handleMutationError = useCallback((error: unknown, fallback: string) => {
    if (error instanceof GatewayApiError && error.isManagedLocked) {
      setManagedLocked(true);
      setManagedLockMessage(error.message);
      setLastError(error.message);
      return;
    }
    setLastError(error instanceof Error ? error.message : fallback);
  }, []);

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

  const refreshMemory = useCallback(async (scope?: MemoryScope, limit?: number) => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      setMemoryDisabled(false);
      setMemory(DEFAULT_MEMORY_PREVIEW);
      return;
    }
    const epoch = connectionEpochRef.current;
    memoryRequestSeqRef.current += 1;
    const reqSeq = memoryRequestSeqRef.current;
    try {
      const entries = await client.listMemory(scope, limit);
      if (connectionEpochRef.current !== epoch || memoryRequestSeqRef.current !== reqSeq) {
        return;
      }
      setMemoryDisabled(false);
      setMemory(entries.map(toMemoryEntry));
      setUsingOfflineCatalog(false);
      setLastError(null);
    } catch (error) {
      if (connectionEpochRef.current !== epoch || memoryRequestSeqRef.current !== reqSeq) {
        return;
      }
      if (error instanceof GatewayApiError && error.status === 404) {
        setMemoryDisabled(true);
        setMemory([]);
        return;
      }
      setLastError(error instanceof Error ? error.message : "Failed to load memory entries");
    }
  }, []);

  const searchMemory = useCallback(
    async (query: string, scope?: MemoryScope, limit?: number): Promise<boolean> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return false;
      }
      const epoch = connectionEpochRef.current;
      memoryRequestSeqRef.current += 1;
      const reqSeq = memoryRequestSeqRef.current;
      try {
        const result = await client.searchMemory(query, scope, limit);
        if (connectionEpochRef.current !== epoch || memoryRequestSeqRef.current !== reqSeq) {
          return false;
        }
        setMemoryDisabled(false);
        setMemory(result.entries.map(toMemoryEntry));
        setUsingOfflineCatalog(false);
        setLastError(null);
        return true;
      } catch (error) {
        if (connectionEpochRef.current !== epoch || memoryRequestSeqRef.current !== reqSeq) {
          return false;
        }
        if (
          error instanceof GatewayApiError &&
          error.status === 404 &&
          error.message.toLowerCase().includes("disabled")
        ) {
          setMemoryDisabled(true);
          setMemory([]);
          return false;
        }
        setLastError(error instanceof Error ? error.message : "Failed to search memory entries");
        return false;
      }
    },
    [],
  );

  const refreshToolsets = useCallback(async (): Promise<boolean> => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      setToolsets(null);
      setToolsetsLoading(false);
      setToolsetsError(null);
      return false;
    }
    const epoch = connectionEpochRef.current;
    toolsetsSeqRef.current += 1;
    const reqSeq = toolsetsSeqRef.current;
    setToolsetsLoading(true);
    setToolsetsError(null);
    try {
      const result = await client.listToolsets();
      if (connectionEpochRef.current !== epoch || toolsetsSeqRef.current !== reqSeq) {
        return false;
      }
      setToolsets(result);
      setToolsetsLoading(false);
      setToolsetsError(null);
      return true;
    } catch (error) {
      if (connectionEpochRef.current !== epoch || toolsetsSeqRef.current !== reqSeq) {
        return false;
      }
      setToolsetsLoading(false);
      setToolsetsError(error instanceof Error ? error.message : "Failed to load toolsets");
      return false;
    }
  }, []);

  const refreshSkills = useCallback(async (): Promise<boolean> => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      setSkills(null);
      setSkillsLoading(false);
      setSkillsError(null);
      return false;
    }
    const epoch = connectionEpochRef.current;
    skillsSeqRef.current += 1;
    const reqSeq = skillsSeqRef.current;
    setSkillsLoading(true);
    setSkillsError(null);
    try {
      const result = await client.listSkills();
      if (connectionEpochRef.current !== epoch || skillsSeqRef.current !== reqSeq) {
        return false;
      }
      setSkills(result);
      setSkillsLoading(false);
      setSkillsError(null);
      return true;
    } catch (error) {
      if (connectionEpochRef.current !== epoch || skillsSeqRef.current !== reqSeq) {
        return false;
      }
      setSkillsLoading(false);
      setSkillsError(error instanceof Error ? error.message : "Failed to load skills");
      return false;
    }
  }, []);

  const refreshOperations = useCallback(async () => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      setUsingOfflineCatalog(true);
      setGatewayStatus(null);
      setGatewayConfig(null);
      setPairingStatus(null);
      setToolsets(null);
      setToolsetsLoading(false);
      setToolsetsError(null);
      setSkills(null);
      setSkillsLoading(false);
      setSkillsError(null);
      setMemoryDisabled(false);
      return;
    }
    const epoch = connectionEpochRef.current;
    operationsRequestSeqRef.current += 1;
    const opsSeq = operationsRequestSeqRef.current;
    memoryRequestSeqRef.current += 1;
    const memSeq = memoryRequestSeqRef.current;
    toolsetsSeqRef.current += 1;
    const tsSeq = toolsetsSeqRef.current;
    setToolsetsLoading(true);
    setToolsetsError(null);
    skillsSeqRef.current += 1;
    const skillsSeq = skillsSeqRef.current;
    setSkillsLoading(true);
    setSkillsError(null);
    try {
      const memoryPromise = client
        .listMemory()
        .then((entries) => ({ kind: "ok" as const, entries }))
        .catch((error: unknown) => {
          if (error instanceof GatewayApiError && error.status === 404) {
            return { kind: "disabled" as const };
          }
          return { kind: "unavailable" as const };
        });
      const toolsetsPromise = client
        .listToolsets()
        .then((data) => ({ kind: "ok" as const, data }))
        .catch((error: unknown) => ({
          kind: "error" as const,
          message: error instanceof Error ? error.message : "Failed to load toolsets",
        }));
      const skillsPromise = client
        .listSkills()
        .then((data) => ({ kind: "ok" as const, data }))
        .catch((error: unknown) => ({
          kind: "error" as const,
          message: error instanceof Error ? error.message : "Failed to load skills",
        }));
      const [
        jobs,
        remoteTools,
        memoryOutcome,
        remoteKanban,
        status,
        pairing,
        config,
        toolsetsOutcome,
        skillsOutcome,
      ] = await Promise.all([
        client.listCronJobs().catch(() => [] as CronJobRecord[]),
        client.listToolsOptional(),
        memoryPromise,
        client.listKanbanOptional(),
        client.getStatus().catch(() => null),
        client.getPairingStatus().catch(() => null),
        client.getConfig().catch(() => null),
        toolsetsPromise,
        skillsPromise,
      ]);
      if (connectionEpochRef.current !== epoch || operationsRequestSeqRef.current !== opsSeq) {
        return;
      }
      setCronJobs(jobs);
      setTools(remoteTools ?? DEFAULT_TOOL_CATALOG);
      setKanban(remoteKanban ?? DEFAULT_KANBAN_PREVIEW);
      setGatewayStatus(status);
      setPairingStatus(pairing);
      setGatewayConfig(config);
      if (config !== null) {
        if (config.managed_locked) {
          setManagedLocked(true);
          setManagedLockMessage((prev) => prev ?? "Gateway is managed (read-only).");
        } else {
          setManagedLocked(false);
          setManagedLockMessage(null);
        }
      }
      if (toolsetsSeqRef.current === tsSeq) {
        setToolsetsLoading(false);
        if (toolsetsOutcome.kind === "ok") {
          setToolsets(toolsetsOutcome.data);
          setToolsetsError(null);
        } else {
          setToolsetsError(toolsetsOutcome.message);
        }
      }
      if (skillsSeqRef.current === skillsSeq) {
        setSkillsLoading(false);
        if (skillsOutcome.kind === "ok") {
          setSkills(skillsOutcome.data);
          setSkillsError(null);
        } else {
          setSkillsError(skillsOutcome.message);
        }
      }

      let legacyMemory: MemoryEntry[] | null = null;
      if (memoryRequestSeqRef.current === memSeq) {
        if (memoryOutcome.kind === "ok") {
          setMemoryDisabled(false);
          setMemory(memoryOutcome.entries.map(toMemoryEntry));
        } else if (memoryOutcome.kind === "disabled") {
          setMemoryDisabled(true);
          setMemory([]);
        } else {
          legacyMemory = await client.listMemoryOptional();
          if (connectionEpochRef.current !== epoch || operationsRequestSeqRef.current !== opsSeq) {
            return;
          }
          if (memoryRequestSeqRef.current === memSeq) {
            setMemoryDisabled(false);
            setMemory(legacyMemory ?? DEFAULT_MEMORY_PREVIEW);
          }
        }
      }
      if (connectionEpochRef.current !== epoch || operationsRequestSeqRef.current !== opsSeq) {
        return;
      }
      setUsingOfflineCatalog(
        remoteTools === null &&
          memoryOutcome.kind === "unavailable" &&
          legacyMemory === null &&
          remoteKanban === null,
      );
    } catch (error) {
      if (connectionEpochRef.current !== epoch || operationsRequestSeqRef.current !== opsSeq) {
        return;
      }
      if (toolsetsSeqRef.current === tsSeq) {
        setToolsetsLoading(false);
      }
      if (skillsSeqRef.current === skillsSeq) {
        setSkillsLoading(false);
      }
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
      const prev = prevConnectionStateRef.current;
      prevConnectionStateRef.current = next;
      setConnectionState(next);
      setActiveWsUrl(client.activeWebSocketUrl);
      if (next === "disconnected" || (prev === "connected" && next !== "connected")) {
        connectionEpochRef.current += 1;
        sessionRequestSeqRef.current += 1;
        operationsRequestSeqRef.current += 1;
        memoryRequestSeqRef.current += 1;
        toolsetsSeqRef.current += 1;
        skillsSeqRef.current += 1;
        modelSwitchSeqRef.current += 1;
        modelsSeqRef.current += 1;
        sessionActionSeqRef.current += 1;
        resetLiveAdminState();
        setMemory(DEFAULT_MEMORY_PREVIEW);
        setUsingOfflineCatalog(true);
      }
    });
    return () => {
      offEvent();
      offState();
    };
  }, [handleGatewayEvent, resetLiveAdminState]);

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
    connectionEpochRef.current += 1;
    const epoch = connectionEpochRef.current;
    operationsRequestSeqRef.current += 1;
    memoryRequestSeqRef.current += 1;
    toolsetsSeqRef.current += 1;
    skillsSeqRef.current += 1;
    modelSwitchSeqRef.current += 1;
    modelsSeqRef.current += 1;
    sessionActionSeqRef.current += 1;
    setLastError(null);
    resetLiveAdminState();
    try {
      const result = await client.getHealth();
      setHealth(result.health);
      setLatencyMs(result.latencyMs);
    } catch {
      // Allow WebSocket attempt even when HTTP health fails or CORS blocks /healthz.
    }

    try {
      await client.connect();
      if (connectionEpochRef.current !== epoch) {
        return;
      }
      setActiveWsUrl(client.activeWebSocketUrl);
      const rpcHealth = await client.rpcHealth();
      if (connectionEpochRef.current !== epoch) {
        return;
      }
      setHealth(rpcHealth);
      modelsSeqRef.current += 1;
      const modelsSeq = modelsSeqRef.current;
      const models = await client.listModels().catch(() => []);
      if (connectionEpochRef.current !== epoch) {
        return;
      }
      if (modelsSeqRef.current === modelsSeq && models.length > 0) {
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
  }, [refreshOperations, refreshSessions, resetLiveAdminState]);

  const disconnectGateway = useCallback(() => {
    connectionEpochRef.current += 1;
    sessionRequestSeqRef.current += 1;
    turnRequestSeqRef.current += 1;
    operationsRequestSeqRef.current += 1;
    memoryRequestSeqRef.current += 1;
    toolsetsSeqRef.current += 1;
    skillsSeqRef.current += 1;
    modelSwitchSeqRef.current += 1;
    modelsSeqRef.current += 1;
    sessionActionSeqRef.current += 1;
    abortControllerRef.current?.abort();
    clientRef.current?.disconnect();
    setIsTurnRunning(false);
    setLoadingHistory(false);
    setStreamText("");
    setStreamReasoning("");
    setLiveTools([]);
    resetLiveAdminState();
    setMemory(DEFAULT_MEMORY_PREVIEW);
    setUsingOfflineCatalog(true);
    updatePendingApprovals(() => []);
  }, [resetLiveAdminState, updatePendingApprovals]);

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

  const switchSessionModel = useCallback(
    async (sessionId: string, model: string): Promise<SetSessionModelResponse | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      modelSwitchSeqRef.current += 1;
      const reqSeq = modelSwitchSeqRef.current;
      try {
        const result = await client.setSessionModel(sessionId, model);
        if (connectionEpochRef.current !== epoch || modelSwitchSeqRef.current !== reqSeq) {
          return null;
        }
        setSelectedModel(result.model);
        setAvailableModels((prev) =>
          prev.includes(result.model) ? prev : [result.model, ...prev],
        );
        setLastError(null);
        modelsSeqRef.current += 1;
        const modelsSeq = modelsSeqRef.current;
        const refreshed = await client.listModels().catch(() => []);
        if (connectionEpochRef.current !== epoch || modelSwitchSeqRef.current !== reqSeq) {
          return null;
        }
        if (modelsSeqRef.current === modelsSeq && refreshed.length > 0) {
          const ids = refreshed.map((entry) => entry.id).filter(Boolean);
          if (ids.length > 0) {
            setAvailableModels(ids.includes(result.model) ? ids : [result.model, ...ids]);
          }
        }
        return result;
      } catch (error) {
        if (connectionEpochRef.current !== epoch || modelSwitchSeqRef.current !== reqSeq) {
          return null;
        }
        handleMutationError(error, "Failed to switch model");
        return null;
      }
    },
    [handleMutationError],
  );

  const runSessionAction = useCallback(
    async <T>(
      sessionId: string,
      kind: "compact" | "undo",
      action: (client: HermesGatewayClient) => Promise<T>,
      fallbackError: string,
    ): Promise<T | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected" || sessionActionPendingRef.current) {
        return null;
      }
      const epoch = connectionEpochRef.current;
      sessionActionSeqRef.current += 1;
      const reqSeq = sessionActionSeqRef.current;
      sessionActionPendingRef.current = true;
      if (kind === "compact") {
        setCompactingSessionId(sessionId);
      } else {
        setUndoingSessionId(sessionId);
      }
      try {
        const result = await action(client);
        if (connectionEpochRef.current !== epoch || sessionActionSeqRef.current !== reqSeq) {
          return null;
        }
        setLastError(null);
        let refreshHistorySeq: number | null = null;
        if (activeSessionRef.current === sessionId) {
          sessionRequestSeqRef.current += 1;
          refreshHistorySeq = sessionRequestSeqRef.current;
          setLoadingHistory(false);
        }
        const [refreshedSessions, refreshedHistory] = await Promise.all([
          client.listSessions({ limit: 50, offset: 0 }).catch(() => null),
          refreshHistorySeq !== null
            ? client.getSessionHistory(sessionId).catch(() => null)
            : Promise.resolve(null),
        ]);
        if (connectionEpochRef.current !== epoch || sessionActionSeqRef.current !== reqSeq) {
          return null;
        }
        if (refreshedSessions !== null) {
          setSessions(refreshedSessions);
        }
        if (
          refreshHistorySeq !== null &&
          refreshedHistory !== null &&
          activeSessionRef.current === sessionId &&
          sessionRequestSeqRef.current === refreshHistorySeq
        ) {
          setMessages(refreshedHistory);
        }
        return result;
      } catch (error) {
        if (connectionEpochRef.current !== epoch || sessionActionSeqRef.current !== reqSeq) {
          return null;
        }
        handleMutationError(error, fallbackError);
        return null;
      } finally {
        if (connectionEpochRef.current === epoch && sessionActionSeqRef.current === reqSeq) {
          sessionActionPendingRef.current = false;
          if (kind === "compact") {
            setCompactingSessionId(null);
          } else {
            setUndoingSessionId(null);
          }
        }
      }
    },
    [handleMutationError],
  );

  const compactSession = useCallback(
    (sessionId: string): Promise<CompactSessionResponse | null> =>
      runSessionAction(
        sessionId,
        "compact",
        (client) => client.compactSession(sessionId),
        "Failed to compact session",
      ),
    [runSessionAction],
  );

  const undoSession = useCallback(
    (sessionId: string): Promise<UndoSessionResponse | null> =>
      runSessionAction(
        sessionId,
        "undo",
        (client) => client.undoSession(sessionId),
        "Failed to undo session",
      ),
    [runSessionAction],
  );

  const forkSession = useCallback(
    async (sessionId: string, body?: ForkSessionRequest): Promise<SessionMetadata | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      sessionRequestSeqRef.current += 1;
      const sessionSeq = sessionRequestSeqRef.current;
      try {
        const forked = await client.forkSession(sessionId, body);
        if (connectionEpochRef.current !== epoch || sessionRequestSeqRef.current !== sessionSeq) {
          return null;
        }
        setSessions((prev) => [forked, ...prev.filter((item) => item.id !== forked.id)]);
        turnRequestSeqRef.current += 1;
        activeSessionRef.current = forked.id;
        setActiveSessionId(forked.id);
        setIsTurnRunning(false);
        setLoadingHistory(false);
        setStreamText("");
        setStreamReasoning("");
        setLiveTools([]);
        const history = await client.getSessionHistory(forked.id).catch(() => [] as Message[]);
        if (
          connectionEpochRef.current !== epoch ||
          sessionRequestSeqRef.current !== sessionSeq ||
          activeSessionRef.current !== forked.id
        ) {
          return forked;
        }
        setMessages(history);
        setLastError(null);
        return forked;
      } catch (error) {
        if (connectionEpochRef.current !== epoch || sessionRequestSeqRef.current !== sessionSeq) {
          return null;
        }
        handleMutationError(error, "Failed to fork session");
        return null;
      }
    },
    [handleMutationError],
  );

  const deleteSession = useCallback(
    async (sessionId: string): Promise<boolean> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return false;
      }
      const epoch = connectionEpochRef.current;
      try {
        await client.deleteSession(sessionId);
        if (connectionEpochRef.current !== epoch) {
          return false;
        }
        setSessions((prev) => prev.filter((item) => item.id !== sessionId));
        updatePendingApprovals((prev) => prev.filter((item) => item.sessionId !== sessionId));
        if (activeSessionRef.current === sessionId) {
          sessionRequestSeqRef.current += 1;
          turnRequestSeqRef.current += 1;
          activeSessionRef.current = null;
          setActiveSessionId(null);
          setMessages([]);
          setIsTurnRunning(false);
          setLoadingHistory(false);
          setStreamText("");
          setStreamReasoning("");
          setLiveTools([]);
        }
        setLastError(null);
        return true;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return false;
        }
        handleMutationError(error, "Failed to delete session");
        return false;
      }
    },
    [handleMutationError, updatePendingApprovals],
  );

  const createJob = useCallback(
    async (input: CreateJobInput): Promise<CronJobRecord | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      const payload: CreateJobRequest = {
        name: input.name,
        schedule: input.schedule,
        prompt: input.prompt,
      };
      if (input.platform !== undefined && input.platform.trim().length > 0) {
        payload.platform = input.platform.trim();
      }
      if (input.target !== undefined && input.target.trim().length > 0) {
        payload.target = input.target.trim();
      }
      try {
        const created = await client.createJob(payload);
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        setCronJobs((prev) => [created, ...prev.filter((item) => item.id !== created.id)]);
        if (input.enabled === false && created.enabled) {
          try {
            const toggled = await client.pauseJob(created.id);
            if (connectionEpochRef.current !== epoch) {
              return null;
            }
            const paused: CronJobRecord = { ...created, enabled: toggled.enabled };
            setCronJobs((prev) => prev.map((item) => (item.id === paused.id ? paused : item)));
            setLastError(null);
            return paused;
          } catch (pauseError) {
            if (connectionEpochRef.current !== epoch) {
              return null;
            }
            const detail = pauseError instanceof Error ? pauseError.message : "unknown error";
            const summary = `Job "${created.name}" was created (currently enabled), but could not be paused: ${detail}`;
            const wrapped =
              pauseError instanceof GatewayApiError
                ? new GatewayApiError(pauseError.status, summary, pauseError.isManagedLocked)
                : new Error(summary);
            handleMutationError(wrapped, summary);
            return created;
          }
        }
        setLastError(null);
        return created;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        handleMutationError(error, "Failed to create cron job");
        return null;
      }
    },
    [handleMutationError],
  );

  const deleteJob = useCallback(
    async (id: string): Promise<boolean> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return false;
      }
      const epoch = connectionEpochRef.current;
      try {
        await client.deleteJob(id);
        if (connectionEpochRef.current !== epoch) {
          return false;
        }
        setCronJobs((prev) => prev.filter((item) => item.id !== id));
        setLastError(null);
        return true;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return false;
        }
        handleMutationError(error, "Failed to delete cron job");
        return false;
      }
    },
    [handleMutationError],
  );

  const pauseJob = useCallback(
    async (id: string): Promise<JobToggleResponse | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      try {
        const toggled = await client.pauseJob(id);
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        setCronJobs((prev) =>
          prev.map((item) =>
            item.id === toggled.id ? { ...item, enabled: toggled.enabled } : item,
          ),
        );
        setLastError(null);
        return toggled;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        handleMutationError(error, "Failed to pause cron job");
        return null;
      }
    },
    [handleMutationError],
  );

  const resumeJob = useCallback(
    async (id: string): Promise<JobToggleResponse | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      try {
        const toggled = await client.resumeJob(id);
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        setCronJobs((prev) =>
          prev.map((item) =>
            item.id === toggled.id ? { ...item, enabled: toggled.enabled } : item,
          ),
        );
        setLastError(null);
        return toggled;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        handleMutationError(error, "Failed to resume cron job");
        return null;
      }
    },
    [handleMutationError],
  );

  const runJob = useCallback(
    async (id: string): Promise<CronRunRecord | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      try {
        const run = await client.runJob(id);
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        setCronJobs((prev) =>
          prev.map((item) =>
            item.id === run.job_id
              ? {
                  ...item,
                  last_run_at: run.finished_at ?? run.started_at,
                  last_status: run.status,
                }
              : item,
          ),
        );
        setLastError(null);
        return run;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        handleMutationError(error, "Failed to run cron job");
        return null;
      }
    },
    [handleMutationError],
  );

  const getJobRuns = useCallback(async (id: string, limit?: number): Promise<CronRunRecord[]> => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      return [];
    }
    return client.getJobRuns(id, limit);
  }, []);

  const upsertMemory = useCallback(
    async (body: UpsertMemoryRequest): Promise<DashboardMemoryEntry | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      try {
        const saved = await client.upsertMemory(body);
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        const mapped = toMemoryEntry(saved);
        setMemoryDisabled(false);
        setMemory((prev) => {
          const exists = prev.some(
            (item) =>
              item.id === mapped.id || (item.scope === mapped.scope && item.key === mapped.key),
          );
          if (exists) {
            return prev.map((item) =>
              item.id === mapped.id || (item.scope === mapped.scope && item.key === mapped.key)
                ? mapped
                : item,
            );
          }
          return [mapped, ...prev];
        });
        setLastError(null);
        return saved;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        if (error instanceof GatewayApiError && error.status === 404) {
          setMemoryDisabled(true);
        }
        handleMutationError(error, "Failed to save memory entry");
        return null;
      }
    },
    [handleMutationError],
  );

  const deleteMemory = useCallback(
    async (scope: MemoryScope, key: string): Promise<boolean> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return false;
      }
      const epoch = connectionEpochRef.current;
      try {
        await client.deleteMemory(scope, key);
        if (connectionEpochRef.current !== epoch) {
          return false;
        }
        setMemory((prev) => prev.filter((item) => !(item.scope === scope && item.key === key)));
        setLastError(null);
        return true;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return false;
        }
        if (
          error instanceof GatewayApiError &&
          error.status === 404 &&
          error.message.toLowerCase().includes("disabled")
        ) {
          setMemoryDisabled(true);
        }
        handleMutationError(error, "Failed to delete memory entry");
        return false;
      }
    },
    [handleMutationError],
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
    compactingSessionId,
    undoingSessionId,
    sessionActionPending,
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
    toolsets,
    toolsetsLoading,
    toolsetsError,
    skills,
    skillsLoading,
    skillsError,
    memory,
    memoryDisabled,
    kanban,
    gatewayStatus,
    gatewayConfig,
    pairingStatus,
    usingOfflineCatalog,
    managedLocked,
    managedLockMessage,
    setTransportMode,
    setSelectedModel,
    updateConnectionSettings,
    clearBearerToken,
    connectGateway,
    disconnectGateway,
    pingHealth,
    refreshSessions,
    refreshOperations,
    refreshToolsets,
    refreshSkills,
    refreshMemory,
    searchMemory,
    createSession,
    selectSession,
    switchSessionModel,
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
    upsertMemory,
    deleteMemory,
    sendMessage,
    steerTurn,
    cancelTurn,
    respondApproval,
    dismissError: () => setLastError(null),
  };
}
