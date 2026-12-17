import {
  Alert,
  Badge,
  Button,
  Card,
  CardContent,
  CardHeader,
  CardTitle,
  Tabs,
  TabsContent,
  TabsList,
  TabsTrigger,
} from "@madronis/react";
import {
  BookOpen,
  CalendarClock,
  ChevronDown,
  ChevronRight,
  Columns3,
  Database,
  Layers,
  Lock,
  Pause,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  Search,
  Settings,
  ShieldCheck,
  Trash2,
  Users,
  Wrench,
  X,
} from "lucide-react";
import type React from "react";
import { useEffect, useId, useRef, useState } from "react";
import { hasControlChars, MAX_MEMORY_QUERY_BYTES } from "@/api/gatewayClient";
import type {
  ConnectionState,
  CronJobRecord,
  CronRunRecord,
  GatewayConfigResponse,
  GatewayStatusResponse,
  KanbanCardItem,
  KanbanColumn,
  MemoryEntry,
  MemoryScope,
  PairingStatusResponse,
  SkillsResponse,
  ToolDescriptor,
  ToolsetsResponse,
  UpsertMemoryRequest,
} from "@/api/types";
import type { CreateJobInput } from "@/state/useGatewayDashboard";

export interface OperationsViewProps {
  connectionState: ConnectionState;
  usingOfflineCatalog: boolean;
  tools: ToolDescriptor[];
  toolsets?: ToolsetsResponse | null;
  toolsetsLoading?: boolean;
  toolsetsError?: string | null;
  skills?: SkillsResponse | null;
  skillsLoading?: boolean;
  skillsError?: string | null;
  memory: MemoryEntry[];
  memoryDisabled?: boolean;
  cronJobs: CronJobRecord[];
  kanban: KanbanCardItem[];
  gatewayStatus?: GatewayStatusResponse | null;
  gatewayConfig?: GatewayConfigResponse | null;
  pairingStatus?: PairingStatusResponse | null;
  managedLocked?: boolean;
  managedLockMessage?: string | null;
  error?: string | null;
  onDismissError?: () => void;
  onRefresh: () => void;
  onRefreshToolsets?: () => Promise<boolean> | undefined;
  onRefreshSkills?: () => Promise<boolean> | undefined;
  onRefreshMemory?: (scope?: MemoryScope) => Promise<void> | undefined;
  onSearchMemory?: (query: string, scope?: MemoryScope, limit?: number) => Promise<boolean>;
  onUpsertMemory?: (body: UpsertMemoryRequest) => Promise<unknown>;
  onDeleteMemory?: (scope: MemoryScope, key: string) => Promise<unknown>;
  onCreateJob?: (input: CreateJobInput) => Promise<unknown>;
  onDeleteJob?: (id: string) => Promise<unknown>;
  onPauseJob?: (id: string) => Promise<unknown>;
  onResumeJob?: (id: string) => Promise<unknown>;
  onRunJob?: (id: string) => Promise<CronRunRecord | null>;
  onLoadJobRuns?: (id: string) => Promise<CronRunRecord[]>;
}

const KANBAN_COLUMNS: ReadonlyArray<{ id: KanbanColumn; label: string }> = [
  { id: "backlog", label: "Backlog" },
  { id: "in_progress", label: "In Progress" },
  { id: "review", label: "Review" },
  { id: "done", label: "Done" },
];

type MemoryScopeFilter = "all" | MemoryScope;

interface JobRunsState {
  loading: boolean;
  runs: CronRunRecord[];
  error: string | null;
}

const INPUT_CLASS =
  "w-full rounded-md border border-line-control bg-inset px-2.5 py-1.5 text-xs text-content placeholder:text-content-muted";

function memoryIdentity(scope: string, key: string): string {
  return `${scope}\0${key}`;
}

function isWritableMemoryScope(scope: MemoryEntry["scope"]): scope is MemoryScope {
  return scope === "agent" || scope === "user";
}

function parseTags(raw: string): string[] {
  return raw
    .split(",")
    .map((tag) => tag.trim())
    .filter((tag) => tag.length > 0);
}

export function OperationsView({
  connectionState,
  usingOfflineCatalog,
  tools,
  toolsets = null,
  toolsetsLoading = false,
  toolsetsError = null,
  skills = null,
  skillsLoading = false,
  skillsError = null,
  memory,
  memoryDisabled = false,
  cronJobs,
  kanban,
  gatewayStatus = null,
  gatewayConfig = null,
  pairingStatus = null,
  managedLocked = false,
  managedLockMessage = null,
  error = null,
  onDismissError,
  onRefresh,
  onRefreshToolsets,
  onRefreshSkills,
  onRefreshMemory,
  onSearchMemory,
  onUpsertMemory,
  onDeleteMemory,
  onCreateJob,
  onDeleteJob,
  onPauseJob,
  onResumeJob,
  onRunJob,
  onLoadJobRuns,
}: OperationsViewProps): React.JSX.Element {
  const isConnected = connectionState === "connected";
  const mutationsDisabled = !isConnected || managedLocked;

  // Cron job UI state
  const [showNewJobForm, setShowNewJobForm] = useState(false);
  const [jobName, setJobName] = useState("");
  const [jobSchedule, setJobSchedule] = useState("");
  const [jobPrompt, setJobPrompt] = useState("");
  const [jobEnabled, setJobEnabled] = useState(true);
  const [jobFormError, setJobFormError] = useState<string | null>(null);
  const [creatingJob, setCreatingJob] = useState(false);
  const [busyJobId, setBusyJobId] = useState<string | null>(null);
  const [runningJobId, setRunningJobId] = useState<string | null>(null);
  const [confirmDeleteJobId, setConfirmDeleteJobId] = useState<string | null>(null);
  const [expandedRunsJobId, setExpandedRunsJobId] = useState<string | null>(null);
  const [jobRunsById, setJobRunsById] = useState<Record<string, JobRunsState>>({});
  const runsEpochRef = useRef(0);
  const jobRunsSeqRef = useRef(new Map<string, number>());

  // Memory UI state
  const [scopeFilter, setScopeFilter] = useState<MemoryScopeFilter>("all");
  const [memSearchQuery, setMemSearchQuery] = useState("");
  const [activeSearchQuery, setActiveSearchQuery] = useState<string | null>(null);
  const [memSearchError, setMemSearchError] = useState<string | null>(null);
  const [memSearching, setMemSearching] = useState(false);
  const memSearchSeqRef = useRef(0);
  const [showMemoryForm, setShowMemoryForm] = useState(false);
  const [memScope, setMemScope] = useState<MemoryScope>("agent");
  const [memKey, setMemKey] = useState("");
  const [memContent, setMemContent] = useState("");
  const [memTags, setMemTags] = useState("");
  const [memFormError, setMemFormError] = useState<string | null>(null);
  const [savingMemory, setSavingMemory] = useState(false);
  const [busyMemoryId, setBusyMemoryId] = useState<string | null>(null);
  const [confirmDeleteMemoryId, setConfirmDeleteMemoryId] = useState<string | null>(null);

  // Skills filter state
  const [skillFilter, setSkillFilter] = useState("");

  const jobNameId = useId();
  const jobScheduleId = useId();
  const jobPromptId = useId();
  const jobEnabledId = useId();
  const memSearchId = useId();
  const memScopeId = useId();
  const memKeyId = useId();
  const memContentId = useId();
  const memTagsId = useId();
  const skillFilterId = useId();

  const prevConnLockRef = useRef({ isConnected, managedLocked });
  useEffect(() => {
    const prev = prevConnLockRef.current;
    prevConnLockRef.current = { isConnected, managedLocked };
    if (!isConnected || prev.managedLocked !== managedLocked) {
      setConfirmDeleteJobId(null);
      setConfirmDeleteMemoryId(null);
      runsEpochRef.current += 1;
      memSearchSeqRef.current += 1;
      jobRunsSeqRef.current.clear();
      setExpandedRunsJobId(null);
      setJobRunsById({});
      setMemSearching(false);
      if (!isConnected) {
        setRunningJobId(null);
        setMemSearchQuery("");
        setActiveSearchQuery(null);
        setMemSearchError(null);
        setSkillFilter("");
      }
    }
  }, [isConnected, managedLocked]);

  const visibleMemory =
    scopeFilter === "all" ? memory : memory.filter((entry) => entry.scope === scopeFilter);

  const normalizedSkillFilter = skillFilter.trim().toLowerCase();
  const skillEntries = skills?.skills ?? [];
  const filteredSkills = normalizedSkillFilter
    ? skillEntries.filter(
        (skill) =>
          skill.name.toLowerCase().includes(normalizedSkillFilter) ||
          skill.description.toLowerCase().includes(normalizedSkillFilter) ||
          (skill.category ?? "").toLowerCase().includes(normalizedSkillFilter),
      )
    : skillEntries;

  const handleCreateJobSubmit = async (event: React.FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    const name = jobName.trim();
    const schedule = jobSchedule.trim();
    const prompt = jobPrompt.trim();
    if (!name || !schedule || !prompt) {
      setJobFormError("Name, schedule, and prompt are required.");
      return;
    }
    if (!onCreateJob || mutationsDisabled) {
      return;
    }
    setJobFormError(null);
    setCreatingJob(true);
    try {
      const result = await onCreateJob({ name, schedule, prompt, enabled: jobEnabled });
      if (result !== null) {
        setJobName("");
        setJobSchedule("");
        setJobPrompt("");
        setJobEnabled(true);
        setShowNewJobForm(false);
      }
    } finally {
      setCreatingJob(false);
    }
  };

  const handleToggleJob = async (job: CronJobRecord): Promise<void> => {
    const handler = job.enabled ? onPauseJob : onResumeJob;
    if (!handler || mutationsDisabled) {
      return;
    }
    setBusyJobId(job.id);
    setConfirmDeleteJobId(null);
    try {
      await handler(job.id);
    } finally {
      setBusyJobId((prev) => (prev === job.id ? null : prev));
    }
  };

  const handleConfirmDeleteJob = async (jobId: string): Promise<void> => {
    if (!onDeleteJob || mutationsDisabled) {
      return;
    }
    setBusyJobId(jobId);
    try {
      const result = await onDeleteJob(jobId);
      if (result !== false && result !== null) {
        jobRunsSeqRef.current.delete(jobId);
        setExpandedRunsJobId((prev) => (prev === jobId ? null : prev));
        setJobRunsById((prev) =>
          jobId in prev
            ? Object.fromEntries(Object.entries(prev).filter(([key]) => key !== jobId))
            : prev,
        );
      }
    } finally {
      setBusyJobId((prev) => (prev === jobId ? null : prev));
      setConfirmDeleteJobId((prev) => (prev === jobId ? null : prev));
    }
  };

  const handleToggleRuns = async (jobId: string): Promise<void> => {
    if (expandedRunsJobId === jobId) {
      setExpandedRunsJobId(null);
      return;
    }
    setExpandedRunsJobId(jobId);
    if (!onLoadJobRuns || !isConnected) {
      return;
    }
    const epoch = runsEpochRef.current;
    const reqSeq = (jobRunsSeqRef.current.get(jobId) ?? 0) + 1;
    jobRunsSeqRef.current.set(jobId, reqSeq);
    setJobRunsById((prev) => ({
      ...prev,
      [jobId]: { loading: true, runs: prev[jobId]?.runs ?? [], error: null },
    }));
    try {
      const runs = await onLoadJobRuns(jobId);
      if (runsEpochRef.current !== epoch || jobRunsSeqRef.current.get(jobId) !== reqSeq) {
        return;
      }
      setJobRunsById((prev) => ({
        ...prev,
        [jobId]: { loading: false, runs, error: null },
      }));
    } catch (loadError) {
      if (runsEpochRef.current !== epoch || jobRunsSeqRef.current.get(jobId) !== reqSeq) {
        return;
      }
      const message =
        loadError instanceof Error ? loadError.message : "Failed to load job run history";
      setJobRunsById((prev) => ({
        ...prev,
        [jobId]: { loading: false, runs: prev[jobId]?.runs ?? [], error: message },
      }));
    }
  };

  const handleRunJob = async (jobId: string): Promise<void> => {
    if (!onRunJob || mutationsDisabled || busyJobId === jobId || runningJobId !== null) {
      return;
    }
    const epoch = runsEpochRef.current;
    setRunningJobId(jobId);
    setConfirmDeleteJobId(null);
    try {
      const run = await onRunJob(jobId);
      if (runsEpochRef.current !== epoch) {
        return;
      }
      if (run) {
        const nextSeq = (jobRunsSeqRef.current.get(jobId) ?? 0) + 1;
        jobRunsSeqRef.current.set(jobId, nextSeq);
        setJobRunsById((prev) => {
          const existing = prev[jobId]?.runs ?? [];
          const deduped = [run, ...existing.filter((item) => item.id !== run.id)];
          return {
            ...prev,
            [jobId]: { loading: false, runs: deduped, error: null },
          };
        });
        setExpandedRunsJobId(jobId);
      }
    } finally {
      setRunningJobId((prev) => (prev === jobId ? null : prev));
    }
  };

  const handleSelectScopeFilter = (next: MemoryScopeFilter): void => {
    memSearchSeqRef.current += 1;
    setScopeFilter(next);
    setConfirmDeleteMemoryId(null);
    setMemSearchQuery("");
    setActiveSearchQuery(null);
    setMemSearchError(null);
    setMemSearching(false);
    if (isConnected && onRefreshMemory) {
      void onRefreshMemory(next === "all" ? undefined : next);
    }
  };

  const handleMemorySearchSubmit = async (
    event: React.FormEvent<HTMLFormElement>,
  ): Promise<void> => {
    event.preventDefault();
    if (!isConnected || memoryDisabled) {
      return;
    }
    const trimmed = memSearchQuery.trim();
    if (trimmed.length === 0) {
      memSearchSeqRef.current += 1;
      setMemSearchQuery("");
      setActiveSearchQuery(null);
      setMemSearchError(null);
      setMemSearching(false);
      if (onRefreshMemory) {
        await onRefreshMemory(scopeFilter === "all" ? undefined : scopeFilter);
      }
      return;
    }
    if (new TextEncoder().encode(trimmed).length > MAX_MEMORY_QUERY_BYTES) {
      setMemSearchError(`Search query must be at most ${MAX_MEMORY_QUERY_BYTES} UTF-8 bytes.`);
      return;
    }
    if (hasControlChars(trimmed)) {
      setMemSearchError("Search query must not contain control characters.");
      return;
    }
    if (!onSearchMemory) {
      return;
    }
    memSearchSeqRef.current += 1;
    const searchSeq = memSearchSeqRef.current;
    const epoch = runsEpochRef.current;
    setMemSearchError(null);
    setMemSearching(true);
    try {
      const ok = await onSearchMemory(trimmed, scopeFilter === "all" ? undefined : scopeFilter);
      if (runsEpochRef.current !== epoch || memSearchSeqRef.current !== searchSeq) {
        return;
      }
      if (ok !== false) {
        setActiveSearchQuery(trimmed);
      }
    } catch (searchError) {
      if (runsEpochRef.current === epoch && memSearchSeqRef.current === searchSeq) {
        setMemSearchError(
          searchError instanceof Error ? searchError.message : "Failed to search memory entries",
        );
      }
    } finally {
      if (runsEpochRef.current === epoch && memSearchSeqRef.current === searchSeq) {
        setMemSearching(false);
      }
    }
  };

  const handleClearMemorySearch = (): void => {
    memSearchSeqRef.current += 1;
    setMemSearchQuery("");
    setActiveSearchQuery(null);
    setMemSearchError(null);
    setMemSearching(false);
    if (isConnected && !memoryDisabled && onRefreshMemory) {
      void onRefreshMemory(scopeFilter === "all" ? undefined : scopeFilter);
    }
  };

  const handleEditMemory = (entry: MemoryEntry): void => {
    if (!isWritableMemoryScope(entry.scope)) {
      return;
    }
    setMemScope(entry.scope);
    setMemKey(entry.key);
    setMemContent(entry.content ?? entry.summary);
    setMemTags((entry.tags ?? []).join(", "));
    setMemFormError(null);
    setShowMemoryForm(true);
  };

  const handleMemorySubmit = async (event: React.FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    const key = memKey.trim();
    if (!key) {
      setMemFormError("Memory key is required.");
      return;
    }
    if (!onUpsertMemory || mutationsDisabled || memoryDisabled) {
      return;
    }
    setMemFormError(null);
    setSavingMemory(true);
    try {
      const result = await onUpsertMemory({
        scope: memScope,
        key,
        content: memContent,
        tags: parseTags(memTags),
      });
      if (result !== null) {
        setMemKey("");
        setMemContent("");
        setMemTags("");
        setShowMemoryForm(false);
      }
    } finally {
      setSavingMemory(false);
    }
  };

  const handleConfirmDeleteMemory = async (scope: MemoryScope, key: string): Promise<void> => {
    if (!onDeleteMemory || mutationsDisabled || memoryDisabled) {
      return;
    }
    const id = memoryIdentity(scope, key);
    setBusyMemoryId(id);
    try {
      await onDeleteMemory(scope, key);
    } finally {
      setBusyMemoryId((prev) => (prev === id ? null : prev));
      setConfirmDeleteMemoryId((prev) => (prev === id ? null : prev));
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col gap-4">
      <Card surface="surface">
        <CardHeader className="flex flex-col gap-3 pb-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="m-0 text-base font-semibold tracking-tight text-content">
              Tools, Skills, Memory, Cron &amp; Kanban
            </h2>
            <p className="mt-1 mb-0 text-xs text-content-muted">
              Structured runtime inspector wired to Hermes gateway RPCs and REST endpoints with safe
              offline catalog fallback.
            </p>
            <section
              aria-label="Pairing status"
              className="mt-2 flex flex-wrap items-center gap-1.5"
            >
              {pairingStatus ? (
                <>
                  <Badge tone="neutral">
                    <span className="inline-flex items-center gap-1">
                      <Users aria-hidden="true" className="h-3 w-3" />
                      <span className="tabular-nums">
                        Tracked senders: {pairingStatus.tracked_senders}
                      </span>
                    </span>
                  </Badge>
                  <Badge tone={pairingStatus.locked ? "warning" : "ok"}>
                    <span className="inline-flex items-center gap-1">
                      <Lock aria-hidden="true" className="h-3 w-3" />
                      <span>Pairing: {pairingStatus.locked ? "Locked" : "Open"}</span>
                    </span>
                  </Badge>
                </>
              ) : (
                <Badge tone="neutral">Pairing: Unavailable</Badge>
              )}
              {gatewayStatus ? (
                <Badge tone="info">
                  <span className="tabular-nums">
                    Status: {gatewayStatus.session_count} sessions · {gatewayStatus.job_count} jobs
                  </span>
                </Badge>
              ) : null}
            </section>
          </div>
          <div className="flex items-center gap-2">
            <Badge tone={isConnected ? "ok" : "neutral"}>
              {isConnected ? "Live RPC" : "Offline Preview"}
            </Badge>
            <Button
              leftIcon={<RefreshCw aria-hidden="true" className="h-3.5 w-3.5" />}
              onClick={() => {
                memSearchSeqRef.current += 1;
                setMemSearchQuery("");
                setActiveSearchQuery(null);
                setMemSearchError(null);
                setMemSearching(false);
                onRefresh();
              }}
              size="sm"
              type="button"
              variant="secondary"
            >
              Sync RPC
            </Button>
          </div>
        </CardHeader>
      </Card>

      {managedLocked ? (
        <Alert
          description={
            managedLockMessage ??
            "This Hermes installation is managed and read-only. Administrative writes are disabled."
          }
          title="Managed installation (read-only)"
          tone="warning"
        />
      ) : null}

      {error && (!managedLocked || error !== managedLockMessage) ? (
        <Alert description={error} onDismiss={onDismissError} tone="danger" />
      ) : null}

      {usingOfflineCatalog ? (
        <Alert
          description={
            isConnected
              ? "Cron jobs are synced live via cron.list; extended catalog cards display local workspace defaults until optional discovery endpoints are registered."
              : "Gateway is disconnected. Displaying structured offline preview states until a live gateway connection is established."
          }
          tone="info"
        />
      ) : null}

      <Tabs
        className="flex min-h-0 flex-1 flex-col"
        defaultValue="tools"
        onValueChange={() => {
          setConfirmDeleteJobId(null);
          setConfirmDeleteMemoryId(null);
        }}
      >
        <TabsList aria-label="Operations inspector sections">
          <TabsTrigger value="tools">
            <span className="inline-flex items-center gap-1.5">
              <Wrench aria-hidden="true" className="h-3.5 w-3.5" />
              <span>Tools ({tools.length})</span>
            </span>
          </TabsTrigger>
          <TabsTrigger value="skills">
            <span className="inline-flex items-center gap-1.5">
              <BookOpen aria-hidden="true" className="h-3.5 w-3.5" />
              <span>Skills{isConnected && skills ? ` (${skills.count})` : ""}</span>
            </span>
          </TabsTrigger>
          <TabsTrigger value="memory">
            <span className="inline-flex items-center gap-1.5">
              <Database aria-hidden="true" className="h-3.5 w-3.5" />
              <span>Memory ({memory.length})</span>
            </span>
          </TabsTrigger>
          <TabsTrigger value="cron">
            <span className="inline-flex items-center gap-1.5">
              <CalendarClock aria-hidden="true" className="h-3.5 w-3.5" />
              <span>Cron ({cronJobs.length})</span>
            </span>
          </TabsTrigger>
          <TabsTrigger value="kanban">
            <span className="inline-flex items-center gap-1.5">
              <Columns3 aria-hidden="true" className="h-3.5 w-3.5" />
              <span>Kanban ({kanban.length})</span>
            </span>
          </TabsTrigger>
          <TabsTrigger value="toolsets">
            <span className="inline-flex items-center gap-1.5">
              <Layers aria-hidden="true" className="h-3.5 w-3.5" />
              <span>Toolsets{isConnected && toolsets ? ` (${toolsets.count})` : ""}</span>
            </span>
          </TabsTrigger>
          <TabsTrigger value="config">
            <span className="inline-flex items-center gap-1.5">
              <Settings aria-hidden="true" className="h-3.5 w-3.5" />
              <span>Config</span>
            </span>
          </TabsTrigger>
        </TabsList>

        <TabsContent className="hermes-scroll mt-3 flex-1 overflow-y-auto" value="tools">
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {tools.map((tool) => (
              <Card key={tool.name} surface="surface">
                <CardHeader className="pb-2">
                  <div className="flex items-start justify-between gap-2">
                    <CardTitle className="font-mono text-sm">{tool.name}</CardTitle>
                    <Badge severity={tool.risk}>{tool.risk}</Badge>
                  </div>
                </CardHeader>
                <CardContent className="space-y-3 pt-0">
                  <p className="m-0 text-xs leading-relaxed text-content-secondary">
                    {tool.description}
                  </p>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <Badge tone="neutral">{tool.toolset}</Badge>
                    <Badge tone={tool.enabled ? "ok" : "neutral"}>
                      {tool.enabled ? "Enabled" : "Disabled"}
                    </Badge>
                    {tool.requiresApproval ? (
                      <Badge tone="warning">
                        <span className="inline-flex items-center gap-1">
                          <ShieldCheck aria-hidden="true" className="h-3 w-3" />
                          <span>Approval Gate</span>
                        </span>
                      </Badge>
                    ) : null}
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        </TabsContent>

        <TabsContent className="hermes-scroll mt-3 flex-1 overflow-y-auto" value="skills">
          <Card surface="surface">
            <CardHeader className="flex flex-col gap-3 pb-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <CardTitle className="text-sm">Registered Skills</CardTitle>
                <p className="mt-1 mb-0 text-xs text-content-muted">
                  {isConnected
                    ? "Read-only skill catalog reported by GET /v1/skills."
                    : "Connect to a live Hermes gateway to inspect registered skills."}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {isConnected && skills ? (
                  <>
                    <Badge tone="neutral">
                      <span className="tabular-nums">
                        {skills.count} {skills.count === 1 ? "skill" : "skills"}
                      </span>
                    </Badge>
                    {normalizedSkillFilter && skills.count > 0 ? (
                      <Badge tone="info">
                        <span className="tabular-nums">{filteredSkills.length} matching</span>
                      </Badge>
                    ) : null}
                  </>
                ) : null}
                <Badge tone="neutral">Read-only</Badge>
                <Button
                  aria-label="Refresh skills"
                  disabled={!isConnected || skillsLoading}
                  leftIcon={
                    <RefreshCw
                      aria-hidden="true"
                      className={`h-3.5 w-3.5 ${skillsLoading ? "animate-spin" : ""}`}
                    />
                  }
                  onClick={() => {
                    if (onRefreshSkills) {
                      void onRefreshSkills();
                    } else {
                      onRefresh();
                    }
                  }}
                  size="sm"
                  type="button"
                  variant="secondary"
                >
                  Refresh
                </Button>
              </div>
            </CardHeader>
            <CardContent className="space-y-3 pt-0">
              {isConnected && skillsError ? (
                <Alert description={skillsError} tone="danger" />
              ) : null}
              {isConnected && skills && skills.skills.length > 0 ? (
                <div className="flex flex-wrap items-center gap-2">
                  <label className="sr-only" htmlFor={skillFilterId}>
                    Filter skills
                  </label>
                  <div className="relative min-w-[200px] flex-1">
                    <Search
                      aria-hidden="true"
                      className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-content-muted"
                    />
                    <input
                      className="w-full rounded-md border border-line-control bg-inset py-1.5 pr-3 pl-8 text-xs text-content placeholder:text-content-muted"
                      id={skillFilterId}
                      onChange={(event) => setSkillFilter(event.target.value)}
                      placeholder="Filter by name, description, or category…"
                      type="search"
                      value={skillFilter}
                    />
                  </div>
                  {skillFilter.length > 0 ? (
                    <Button
                      aria-label="Clear skill filter"
                      leftIcon={<X aria-hidden="true" className="h-3 w-3" />}
                      onClick={() => setSkillFilter("")}
                      size="sm"
                      type="button"
                      variant="ghost"
                    >
                      Clear
                    </Button>
                  ) : null}
                </div>
              ) : null}
              {!isConnected ? (
                <div className="rounded-lg border border-dashed border-line-subtle p-6 text-center text-xs text-content-muted">
                  Gateway is disconnected. Connect to load live skills.
                </div>
              ) : skillsLoading && !skills ? (
                <p className="m-0 text-xs text-content-muted" role="status">
                  Loading skills…
                </p>
              ) : !skills ? (
                skillsError ? null : (
                  <div className="rounded-lg border border-dashed border-line-subtle p-6 text-center text-xs text-content-muted">
                    Skill catalog is unavailable on this server.
                  </div>
                )
              ) : skills.skills.length === 0 ? (
                <div className="rounded-lg border border-dashed border-line-subtle p-6 text-center text-xs text-content-muted">
                  No skills are registered on this gateway.
                </div>
              ) : filteredSkills.length === 0 ? (
                <div className="rounded-lg border border-dashed border-line-subtle p-6 text-center text-xs text-content-muted">
                  No skills match your filter.
                </div>
              ) : (
                <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
                  {filteredSkills.map((skill) => {
                    const category = skill.category?.trim() ?? "";
                    const hasDescription = skill.description.trim().length > 0;
                    return (
                      <section
                        aria-label={`Skill ${skill.name}`}
                        className="rounded-lg border border-line-subtle bg-inset p-3"
                        key={skill.name}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <h3 className="m-0 truncate font-mono text-xs font-semibold text-content">
                            {skill.name}
                          </h3>
                          {category.length > 0 ? <Badge tone="accent">{category}</Badge> : null}
                        </div>
                        <p
                          className={`mt-2 mb-0 text-xs leading-relaxed ${
                            hasDescription ? "text-content-secondary" : "text-content-muted"
                          }`}
                        >
                          {hasDescription ? skill.description : "No description"}
                        </p>
                      </section>
                    );
                  })}
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent className="hermes-scroll mt-3 flex-1 space-y-3 overflow-y-auto" value="memory">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <fieldset
              aria-label="Filter memory by scope"
              className="m-0 flex items-center gap-1.5 border-0 p-0"
            >
              {(["all", "agent", "user"] as const).map((scope) => (
                <Button
                  aria-pressed={scopeFilter === scope}
                  key={scope}
                  onClick={() => handleSelectScopeFilter(scope)}
                  size="sm"
                  type="button"
                  variant={scopeFilter === scope ? "primary" : "secondary"}
                >
                  {scope === "all" ? "All" : scope === "agent" ? "Agent" : "User"}
                </Button>
              ))}
            </fieldset>
            <Button
              aria-expanded={showMemoryForm}
              disabled={mutationsDisabled || memoryDisabled || !onUpsertMemory}
              leftIcon={<Plus aria-hidden="true" className="h-3.5 w-3.5" />}
              onClick={() => {
                setMemFormError(null);
                setShowMemoryForm((prev) => !prev);
              }}
              size="sm"
              type="button"
              variant="primary"
            >
              Add memory
            </Button>
          </div>

          <form
            className="flex flex-wrap items-center gap-2"
            onSubmit={(event) => void handleMemorySearchSubmit(event)}
          >
            <label className="sr-only" htmlFor={memSearchId}>
              Search memory
            </label>
            <div className="relative min-w-[200px] flex-1">
              <Search
                aria-hidden="true"
                className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-content-muted"
              />
              <input
                aria-label="Search memory"
                className="w-full rounded-md border border-line-control bg-inset py-1.5 pr-3 pl-8 text-xs text-content placeholder:text-content-muted disabled:cursor-not-allowed disabled:opacity-50"
                disabled={!isConnected || memoryDisabled || memSearching}
                id={memSearchId}
                onChange={(event) => {
                  setMemSearchQuery(event.target.value);
                  if (memSearchError) {
                    setMemSearchError(null);
                  }
                }}
                placeholder="Search memory entries (max 256 UTF-8 bytes)…"
                type="search"
                value={memSearchQuery}
              />
            </div>
            <Button
              disabled={!isConnected || memoryDisabled || memSearching || !onSearchMemory}
              size="sm"
              type="submit"
              variant="secondary"
            >
              {memSearching ? "Searching…" : "Search"}
            </Button>
            {memSearchQuery.length > 0 || activeSearchQuery !== null ? (
              <Button
                aria-label="Clear memory search"
                disabled={!isConnected || memoryDisabled || memSearching}
                leftIcon={<X aria-hidden="true" className="h-3 w-3" />}
                onClick={handleClearMemorySearch}
                size="sm"
                type="button"
                variant="ghost"
              >
                Clear
              </Button>
            ) : null}
          </form>

          {memSearchError ? <Alert description={memSearchError} tone="danger" /> : null}

          {memoryDisabled ? (
            <Alert
              description="Memory storage is disabled on this gateway (HTTP 404)."
              tone="info"
            />
          ) : null}

          {showMemoryForm && !memoryDisabled ? (
            <Card surface="surface">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm">Add or update memory entry</CardTitle>
              </CardHeader>
              <CardContent className="pt-0">
                <form className="space-y-3" onSubmit={(event) => void handleMemorySubmit(event)}>
                  {memFormError ? <Alert description={memFormError} tone="danger" /> : null}
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div>
                      <label
                        className="mb-1 block text-xs font-medium text-content-secondary"
                        htmlFor={memScopeId}
                      >
                        Scope
                      </label>
                      <select
                        className={INPUT_CLASS}
                        id={memScopeId}
                        onChange={(event) =>
                          setMemScope(event.target.value === "user" ? "user" : "agent")
                        }
                        value={memScope}
                      >
                        <option value="agent">agent</option>
                        <option value="user">user</option>
                      </select>
                    </div>
                    <div>
                      <label
                        className="mb-1 block text-xs font-medium text-content-secondary"
                        htmlFor={memKeyId}
                      >
                        Key
                      </label>
                      <input
                        className={INPUT_CLASS}
                        id={memKeyId}
                        maxLength={128}
                        onChange={(event) => setMemKey(event.target.value)}
                        placeholder="e.g. deploy.region"
                        type="text"
                        value={memKey}
                      />
                    </div>
                  </div>
                  <div>
                    <label
                      className="mb-1 block text-xs font-medium text-content-secondary"
                      htmlFor={memContentId}
                    >
                      Content
                    </label>
                    <textarea
                      className={INPUT_CLASS}
                      id={memContentId}
                      maxLength={4096}
                      onChange={(event) => setMemContent(event.target.value)}
                      placeholder="Memory body"
                      rows={3}
                      value={memContent}
                    />
                  </div>
                  <div>
                    <label
                      className="mb-1 block text-xs font-medium text-content-secondary"
                      htmlFor={memTagsId}
                    >
                      Tags (comma-separated)
                    </label>
                    <input
                      className={INPUT_CLASS}
                      id={memTagsId}
                      onChange={(event) => setMemTags(event.target.value)}
                      placeholder="ops, preferences"
                      type="text"
                      value={memTags}
                    />
                  </div>
                  <div className="flex items-center gap-2">
                    <Button
                      disabled={mutationsDisabled || savingMemory}
                      size="sm"
                      type="submit"
                      variant="primary"
                    >
                      {savingMemory ? "Saving…" : "Save memory"}
                    </Button>
                    <Button
                      disabled={savingMemory}
                      onClick={() => {
                        setShowMemoryForm(false);
                        setMemFormError(null);
                      }}
                      size="sm"
                      type="button"
                      variant="secondary"
                    >
                      Cancel
                    </Button>
                  </div>
                </form>
              </CardContent>
            </Card>
          ) : null}

          {!memoryDisabled && visibleMemory.length === 0 ? (
            <Card surface="surface">
              <CardContent className="py-10 text-center text-sm text-content-muted">
                {activeSearchQuery
                  ? `No memory records matched "${activeSearchQuery}".`
                  : "No memory records indexed for this scope yet."}
              </CardContent>
            </Card>
          ) : null}

          {!memoryDisabled && visibleMemory.length > 0 ? (
            <div className="grid gap-3 md:grid-cols-2">
              {visibleMemory.map((entry) => {
                const writableScope = isWritableMemoryScope(entry.scope);
                const id = memoryIdentity(entry.scope, entry.key);
                const isBusy = busyMemoryId === id;
                const confirming = confirmDeleteMemoryId === id;
                const entryDisabled = mutationsDisabled || !writableScope || isBusy;
                return (
                  <Card key={entry.id} surface="surface">
                    <CardHeader className="pb-2">
                      <div className="flex items-center justify-between gap-2">
                        <CardTitle className="font-mono text-sm">{entry.key}</CardTitle>
                        <Badge tone="accent">{entry.scope}</Badge>
                      </div>
                    </CardHeader>
                    <CardContent className="space-y-2 pt-0">
                      <p className="m-0 text-xs leading-relaxed text-content-secondary">
                        {entry.content ?? entry.summary}
                      </p>
                      {entry.tags && entry.tags.length > 0 ? (
                        <div className="flex flex-wrap items-center gap-1">
                          {entry.tags.map((tag) => (
                            <Badge key={tag} tone="neutral">
                              {tag}
                            </Badge>
                          ))}
                        </div>
                      ) : null}
                      <div className="text-[11px] text-content-muted">
                        Updated: {entry.updatedAt}
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5 border-t border-line-subtle/70 pt-2">
                        {confirming && writableScope ? (
                          <>
                            <Button
                              aria-label={`Confirm delete memory ${entry.key}`}
                              disabled={entryDisabled || !onDeleteMemory}
                              onClick={() =>
                                void handleConfirmDeleteMemory(
                                  entry.scope as MemoryScope,
                                  entry.key,
                                )
                              }
                              size="sm"
                              type="button"
                              variant="danger"
                            >
                              Confirm delete
                            </Button>
                            <Button
                              disabled={isBusy}
                              onClick={() => setConfirmDeleteMemoryId(null)}
                              size="sm"
                              type="button"
                              variant="secondary"
                            >
                              Cancel
                            </Button>
                          </>
                        ) : (
                          <>
                            <Button
                              aria-label={`Edit memory ${entry.key}`}
                              disabled={entryDisabled || !onUpsertMemory}
                              leftIcon={<Pencil aria-hidden="true" className="h-3 w-3" />}
                              onClick={() => handleEditMemory(entry)}
                              size="sm"
                              type="button"
                              variant="secondary"
                            >
                              Edit
                            </Button>
                            <Button
                              aria-label={`Delete memory ${entry.key}`}
                              disabled={entryDisabled || !onDeleteMemory}
                              leftIcon={<Trash2 aria-hidden="true" className="h-3 w-3" />}
                              onClick={() => setConfirmDeleteMemoryId(id)}
                              size="sm"
                              type="button"
                              variant="ghost"
                            >
                              Delete
                            </Button>
                          </>
                        )}
                      </div>
                    </CardContent>
                  </Card>
                );
              })}
            </div>
          ) : null}
        </TabsContent>

        <TabsContent className="hermes-scroll mt-3 flex-1 space-y-3 overflow-y-auto" value="cron">
          <div className="flex items-center justify-end">
            <Button
              aria-expanded={showNewJobForm}
              disabled={mutationsDisabled || !onCreateJob}
              leftIcon={<Plus aria-hidden="true" className="h-3.5 w-3.5" />}
              onClick={() => {
                setJobFormError(null);
                setShowNewJobForm((prev) => !prev);
              }}
              size="sm"
              type="button"
              variant="primary"
            >
              New Job
            </Button>
          </div>

          {showNewJobForm ? (
            <Card surface="surface">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm">Create scheduled cron job</CardTitle>
              </CardHeader>
              <CardContent className="pt-0">
                <form className="space-y-3" onSubmit={(event) => void handleCreateJobSubmit(event)}>
                  {jobFormError ? <Alert description={jobFormError} tone="danger" /> : null}
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div>
                      <label
                        className="mb-1 block text-xs font-medium text-content-secondary"
                        htmlFor={jobNameId}
                      >
                        Name
                      </label>
                      <input
                        className={INPUT_CLASS}
                        id={jobNameId}
                        onChange={(event) => setJobName(event.target.value)}
                        placeholder="Nightly Audit"
                        type="text"
                        value={jobName}
                      />
                    </div>
                    <div>
                      <label
                        className="mb-1 block text-xs font-medium text-content-secondary"
                        htmlFor={jobScheduleId}
                      >
                        Schedule
                      </label>
                      <input
                        className={INPUT_CLASS}
                        id={jobScheduleId}
                        onChange={(event) => setJobSchedule(event.target.value)}
                        placeholder="0 2 * * *"
                        type="text"
                        value={jobSchedule}
                      />
                    </div>
                  </div>
                  <div>
                    <label
                      className="mb-1 block text-xs font-medium text-content-secondary"
                      htmlFor={jobPromptId}
                    >
                      Prompt
                    </label>
                    <textarea
                      className={INPUT_CLASS}
                      id={jobPromptId}
                      onChange={(event) => setJobPrompt(event.target.value)}
                      placeholder="Summarize gateway health and alert on anomalies."
                      rows={2}
                      value={jobPrompt}
                    />
                  </div>
                  <label
                    className="inline-flex cursor-pointer items-center gap-2 text-xs text-content-secondary"
                    htmlFor={jobEnabledId}
                  >
                    <input
                      checked={jobEnabled}
                      id={jobEnabledId}
                      onChange={(event) => setJobEnabled(event.target.checked)}
                      type="checkbox"
                    />
                    <span>Enabled</span>
                  </label>
                  <div className="flex items-center gap-2">
                    <Button
                      disabled={mutationsDisabled || creatingJob}
                      size="sm"
                      type="submit"
                      variant="primary"
                    >
                      {creatingJob ? "Creating…" : "Create Job"}
                    </Button>
                    <Button
                      disabled={creatingJob}
                      onClick={() => {
                        setShowNewJobForm(false);
                        setJobFormError(null);
                      }}
                      size="sm"
                      type="button"
                      variant="secondary"
                    >
                      Cancel
                    </Button>
                  </div>
                </form>
              </CardContent>
            </Card>
          ) : null}

          {cronJobs.length === 0 ? (
            <Card surface="surface">
              <CardContent className="py-10 text-center text-sm text-content-muted">
                {isConnected
                  ? "No scheduled cron jobs returned by cron.list."
                  : "Connect to a live Hermes gateway to inspect scheduled cron jobs via cron.list."}
              </CardContent>
            </Card>
          ) : (
            <div className="grid gap-3 md:grid-cols-2">
              {cronJobs.map((job) => {
                const isBusy = busyJobId === job.id || runningJobId === job.id;
                const confirming = confirmDeleteJobId === job.id;
                const isExpanded = expandedRunsJobId === job.id;
                const runsState = jobRunsById[job.id];
                return (
                  <Card key={job.id} surface="surface">
                    <CardHeader className="pb-2">
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <CardTitle className="text-sm">{job.name}</CardTitle>
                          <code className="text-xs text-accent-text">{job.schedule}</code>
                        </div>
                        <Badge tone={job.enabled ? "ok" : "neutral"}>
                          {job.enabled ? "Enabled" : "Paused"}
                        </Badge>
                      </div>
                    </CardHeader>
                    <CardContent className="space-y-2 pt-0 text-xs text-content-secondary">
                      <p className="m-0">{job.prompt}</p>
                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-content-muted">
                        <span>Platform: {job.platform}</span>
                        {job.last_status ? (
                          <Badge tone={job.last_status === "success" ? "ok" : "danger"}>
                            Last: {job.last_status}
                          </Badge>
                        ) : null}
                        {job.next_run_at ? (
                          <span className="tabular-nums">
                            Next: {new Date(job.next_run_at).toLocaleString()}
                          </span>
                        ) : null}
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5 border-t border-line-subtle/70 pt-2">
                        {confirming ? (
                          <>
                            <Button
                              aria-label={`Confirm delete job ${job.name}`}
                              disabled={mutationsDisabled || isBusy || !onDeleteJob}
                              onClick={() => void handleConfirmDeleteJob(job.id)}
                              size="sm"
                              type="button"
                              variant="danger"
                            >
                              Confirm delete
                            </Button>
                            <Button
                              disabled={isBusy}
                              onClick={() => setConfirmDeleteJobId(null)}
                              size="sm"
                              type="button"
                              variant="secondary"
                            >
                              Cancel
                            </Button>
                          </>
                        ) : (
                          <>
                            <Button
                              aria-label={`Run job ${job.name} now`}
                              disabled={
                                mutationsDisabled || isBusy || runningJobId !== null || !onRunJob
                              }
                              leftIcon={<Play aria-hidden="true" className="h-3 w-3" />}
                              onClick={() => void handleRunJob(job.id)}
                              size="sm"
                              type="button"
                              variant="primary"
                            >
                              {runningJobId === job.id ? "Running…" : "Run now"}
                            </Button>
                            <Button
                              aria-label={`${job.enabled ? "Pause" : "Resume"} job ${job.name}`}
                              disabled={
                                mutationsDisabled ||
                                isBusy ||
                                (job.enabled ? !onPauseJob : !onResumeJob)
                              }
                              leftIcon={
                                job.enabled ? (
                                  <Pause aria-hidden="true" className="h-3 w-3" />
                                ) : (
                                  <Play aria-hidden="true" className="h-3 w-3" />
                                )
                              }
                              onClick={() => void handleToggleJob(job)}
                              size="sm"
                              type="button"
                              variant="secondary"
                            >
                              {job.enabled ? "Pause" : "Resume"}
                            </Button>
                            <Button
                              aria-expanded={isExpanded}
                              aria-label={`Runs for job ${job.name}`}
                              disabled={!isConnected || !onLoadJobRuns}
                              leftIcon={
                                isExpanded ? (
                                  <ChevronDown aria-hidden="true" className="h-3 w-3" />
                                ) : (
                                  <ChevronRight aria-hidden="true" className="h-3 w-3" />
                                )
                              }
                              onClick={() => void handleToggleRuns(job.id)}
                              size="sm"
                              type="button"
                              variant="secondary"
                            >
                              Runs
                            </Button>
                            <Button
                              aria-label={`Delete job ${job.name}`}
                              disabled={mutationsDisabled || isBusy || !onDeleteJob}
                              leftIcon={<Trash2 aria-hidden="true" className="h-3 w-3" />}
                              onClick={() => setConfirmDeleteJobId(job.id)}
                              size="sm"
                              type="button"
                              variant="ghost"
                            >
                              Delete
                            </Button>
                          </>
                        )}
                      </div>

                      {isExpanded ? (
                        <div className="mt-2 space-y-1.5 rounded-md border border-line-subtle bg-inset p-2.5 text-[11px]">
                          {runsState?.loading ? (
                            <p className="m-0 text-content-muted">Loading recent runs…</p>
                          ) : runsState?.error ? (
                            <p className="m-0 text-content-secondary">{runsState.error}</p>
                          ) : !runsState || runsState.runs.length === 0 ? (
                            <p className="m-0 text-content-muted">No recorded runs yet.</p>
                          ) : (
                            runsState.runs.map((run) => (
                              <div
                                className="flex flex-col gap-1 border-b border-line-subtle/60 pb-1.5 last:border-b-0 last:pb-0"
                                key={run.id}
                              >
                                <div className="flex items-center justify-between gap-2">
                                  <Badge tone={run.status === "success" ? "ok" : "danger"}>
                                    {run.status}
                                  </Badge>
                                  <time
                                    className="tabular-nums text-content-muted"
                                    dateTime={run.started_at}
                                  >
                                    {run.started_at}
                                  </time>
                                </div>
                                {run.summary ? (
                                  <p className="m-0 text-content-secondary">{run.summary}</p>
                                ) : null}
                              </div>
                            ))
                          )}
                        </div>
                      ) : null}
                    </CardContent>
                  </Card>
                );
              })}
            </div>
          )}
        </TabsContent>

        <TabsContent className="hermes-scroll mt-3 flex-1 overflow-y-auto" value="kanban">
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
            {KANBAN_COLUMNS.map((col) => {
              const items = kanban.filter((card) => card.column === col.id);
              return (
                <section
                  aria-label={`${col.label} column`}
                  className="flex flex-col gap-2 rounded-xl border border-line-subtle bg-surface p-3"
                  key={col.id}
                >
                  <div className="flex items-center justify-between gap-2 border-b border-line-subtle pb-2">
                    <h3 className="m-0 text-xs font-semibold uppercase tracking-wider text-content-secondary">
                      {col.label}
                    </h3>
                    <Badge tone="neutral">{items.length}</Badge>
                  </div>
                  {items.length === 0 ? (
                    <p className="py-4 text-center text-xs text-content-muted">No items</p>
                  ) : (
                    items.map((item) => (
                      <article
                        className="rounded-lg border border-line-subtle bg-inset p-3"
                        key={item.id}
                      >
                        <div className="text-xs font-medium text-content">{item.title}</div>
                        <div className="mt-2 flex items-center justify-between gap-2 text-[11px] text-content-muted">
                          <code>{item.owner}</code>
                          <Badge
                            tone={
                              item.priority === "high"
                                ? "warning"
                                : item.priority === "medium"
                                  ? "accent"
                                  : "neutral"
                            }
                          >
                            {item.priority}
                          </Badge>
                        </div>
                      </article>
                    ))
                  )}
                </section>
              );
            })}
          </div>
        </TabsContent>

        <TabsContent className="hermes-scroll mt-3 flex-1 overflow-y-auto" value="toolsets">
          <Card surface="surface">
            <CardHeader className="flex flex-col gap-3 pb-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <CardTitle className="text-sm">Registered Toolsets</CardTitle>
                <p className="mt-1 mb-0 text-xs text-content-muted">
                  {isConnected
                    ? "Read-only toolset catalog reported by GET /v1/toolsets."
                    : "Connect to a live Hermes gateway to inspect registered toolsets."}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {isConnected && toolsets ? (
                  <>
                    <Badge tone="neutral">
                      <span className="tabular-nums">
                        {toolsets.count} {toolsets.count === 1 ? "toolset" : "toolsets"}
                      </span>
                    </Badge>
                    <Badge tone="info">
                      <span className="tabular-nums">
                        {toolsets.total_tools} total {toolsets.total_tools === 1 ? "tool" : "tools"}
                      </span>
                    </Badge>
                  </>
                ) : null}
                <Badge tone="neutral">Read-only</Badge>
                <Button
                  aria-label="Refresh toolsets"
                  disabled={!isConnected || toolsetsLoading}
                  leftIcon={
                    <RefreshCw
                      aria-hidden="true"
                      className={`h-3.5 w-3.5 ${toolsetsLoading ? "animate-spin" : ""}`}
                    />
                  }
                  onClick={() => {
                    if (onRefreshToolsets) {
                      void onRefreshToolsets();
                    } else {
                      onRefresh();
                    }
                  }}
                  size="sm"
                  type="button"
                  variant="secondary"
                >
                  Refresh
                </Button>
              </div>
            </CardHeader>
            <CardContent className="space-y-3 pt-0">
              {isConnected && toolsetsError ? (
                <Alert description={toolsetsError} tone="danger" />
              ) : null}
              {!isConnected ? (
                <div className="rounded-lg border border-dashed border-line-subtle p-6 text-center text-xs text-content-muted">
                  Gateway is disconnected. Connect to load live toolsets.
                </div>
              ) : toolsetsLoading && !toolsets ? (
                <p className="m-0 text-xs text-content-muted" role="status">
                  Loading toolsets…
                </p>
              ) : !toolsets ? (
                toolsetsError ? null : (
                  <div className="rounded-lg border border-dashed border-line-subtle p-6 text-center text-xs text-content-muted">
                    Toolset catalog is unavailable on this server.
                  </div>
                )
              ) : toolsets.toolsets.length === 0 ? (
                <div className="rounded-lg border border-dashed border-line-subtle p-6 text-center text-xs text-content-muted">
                  No toolsets are registered on this gateway.
                </div>
              ) : (
                <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
                  {toolsets.toolsets.map((group) => (
                    <section
                      aria-label={`Toolset ${group.name}`}
                      className="rounded-lg border border-line-subtle bg-inset p-3"
                      key={group.name}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <h3 className="m-0 truncate font-mono text-xs font-semibold text-content">
                          {group.name}
                        </h3>
                        <Badge tone="neutral">
                          <span className="tabular-nums">
                            {group.tool_count} {group.tool_count === 1 ? "tool" : "tools"}
                          </span>
                        </Badge>
                      </div>
                      {group.tools.length === 0 ? (
                        <p className="mt-2 mb-0 text-[11px] text-content-muted">
                          No tool names enumerated
                        </p>
                      ) : (
                        <ul
                          aria-label={`Tools in ${group.name}`}
                          className="m-0 mt-2 flex list-none flex-wrap gap-1.5 p-0"
                        >
                          {group.tools.map((toolName) => (
                            <li key={toolName}>
                              <Badge tone="accent">
                                <code className="text-[11px]">{toolName}</code>
                              </Badge>
                            </li>
                          ))}
                        </ul>
                      )}
                    </section>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent className="hermes-scroll mt-3 flex-1 overflow-y-auto" value="config">
          <Card surface="surface">
            <CardHeader className="flex flex-row items-center justify-between gap-2 pb-3">
              <div>
                <CardTitle className="text-sm">Gateway Config</CardTitle>
                <p className="mt-1 mb-0 text-xs text-content-muted">
                  {isConnected && gatewayConfig
                    ? "Non-secret runtime parameters reported by GET /api/config."
                    : isConnected
                      ? "Gateway configuration is unavailable on this server."
                      : "Connect to a live Hermes gateway to inspect read-only runtime configuration."}
                </p>
              </div>
              <Badge tone="neutral">Read-only</Badge>
            </CardHeader>
            <CardContent className="pt-0">
              <dl className="m-0 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {(
                  [
                    {
                      field: "bind",
                      label: "Bind address",
                      value:
                        isConnected && gatewayConfig ? (
                          <code className="text-xs text-content">{gatewayConfig.bind}</code>
                        ) : (
                          "—"
                        ),
                    },
                    {
                      field: "port",
                      label: "Port",
                      value:
                        isConnected && gatewayConfig ? (
                          <span className="tabular-nums">{gatewayConfig.port}</span>
                        ) : (
                          "—"
                        ),
                    },
                    {
                      field: "enable_openai_api",
                      label: "OpenAI API",
                      value:
                        isConnected && gatewayConfig ? (
                          <Badge tone={gatewayConfig.enable_openai_api ? "ok" : "neutral"}>
                            {gatewayConfig.enable_openai_api ? "Enabled" : "Disabled"}
                          </Badge>
                        ) : (
                          "—"
                        ),
                    },
                    {
                      field: "allow_from_count",
                      label: "Allowed senders",
                      value:
                        isConnected && gatewayConfig ? (
                          <span className="tabular-nums">{gatewayConfig.allow_from_count}</span>
                        ) : (
                          "—"
                        ),
                    },
                    {
                      field: "allow_admin_from_count",
                      label: "Allowed admins",
                      value:
                        isConnected && gatewayConfig ? (
                          <span className="tabular-nums">
                            {gatewayConfig.allow_admin_from_count}
                          </span>
                        ) : (
                          "—"
                        ),
                    },
                    {
                      field: "whatsapp_configured",
                      label: "WhatsApp",
                      value:
                        isConnected && gatewayConfig ? (
                          <Badge tone={gatewayConfig.whatsapp_configured ? "ok" : "neutral"}>
                            {gatewayConfig.whatsapp_configured ? "Configured" : "Not configured"}
                          </Badge>
                        ) : (
                          "—"
                        ),
                    },
                    {
                      field: "msgraph_configured",
                      label: "Microsoft Graph",
                      value:
                        isConnected && gatewayConfig ? (
                          <Badge tone={gatewayConfig.msgraph_configured ? "ok" : "neutral"}>
                            {gatewayConfig.msgraph_configured ? "Configured" : "Not configured"}
                          </Badge>
                        ) : (
                          "—"
                        ),
                    },
                    {
                      field: "memory_enabled",
                      label: "Memory",
                      value:
                        isConnected && gatewayConfig ? (
                          <Badge tone={gatewayConfig.memory_enabled ? "ok" : "neutral"}>
                            {gatewayConfig.memory_enabled ? "Enabled" : "Disabled"}
                          </Badge>
                        ) : (
                          "—"
                        ),
                    },
                    {
                      field: "memory_max_entries",
                      label: "Memory max entries",
                      value:
                        isConnected && gatewayConfig ? (
                          <span className="tabular-nums">{gatewayConfig.memory_max_entries}</span>
                        ) : (
                          "—"
                        ),
                    },
                    {
                      field: "cron_max_concurrency",
                      label: "Cron max concurrency",
                      value:
                        isConnected && gatewayConfig ? (
                          <span className="tabular-nums">{gatewayConfig.cron_max_concurrency}</span>
                        ) : (
                          "—"
                        ),
                    },
                    {
                      field: "cron_job_timeout_secs",
                      label: "Cron job timeout",
                      value:
                        isConnected && gatewayConfig ? (
                          <span className="tabular-nums">
                            {gatewayConfig.cron_job_timeout_secs}s
                          </span>
                        ) : (
                          "—"
                        ),
                    },
                    {
                      field: "managed_locked",
                      label: "Managed lock",
                      value:
                        isConnected && gatewayConfig ? (
                          <Badge tone={gatewayConfig.managed_locked ? "warning" : "ok"}>
                            {gatewayConfig.managed_locked ? "Locked" : "Unlocked"}
                          </Badge>
                        ) : (
                          "—"
                        ),
                    },
                  ] as const
                ).map((item) => (
                  <div
                    className="rounded-lg border border-line-subtle bg-inset p-3"
                    key={item.field}
                  >
                    <dt className="text-[11px] font-medium text-content-muted">
                      <span>{item.label}</span>{" "}
                      <code className="text-[10px] text-content-secondary">({item.field})</code>
                    </dt>
                    <dd className="m-0 mt-1 text-xs font-semibold text-content">{item.value}</dd>
                  </div>
                ))}
              </dl>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  );
}
