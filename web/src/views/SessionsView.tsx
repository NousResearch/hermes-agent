import { Alert, Badge, Button, Card, CardContent, CardHeader, CardTitle } from "@madronis/react";
import {
  Clock,
  GitFork,
  MessageSquare,
  Minimize2,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  Undo2,
} from "lucide-react";
import type React from "react";
import { useEffect, useId, useRef, useState } from "react";
import { MAX_MODEL_NAME_BYTES, validateModelName } from "@/api/gatewayClient";
import type {
  CompactSessionResponse,
  ConnectionState,
  Message,
  SessionMetadata,
  SetSessionModelResponse,
  UndoSessionResponse,
} from "@/api/types";
import { SafeMarkdown } from "@/components/SafeMarkdown";

export interface SessionsViewProps {
  sessions: SessionMetadata[];
  activeSessionId: string | null;
  messages: Message[];
  loadingSessions: boolean;
  loadingHistory: boolean;
  compactingSessionId?: string | null;
  undoingSessionId?: string | null;
  sessionActionPending?: boolean;
  connectionState?: ConnectionState;
  availableModels?: string[];
  selectedModel?: string;
  managedLocked?: boolean;
  managedLockMessage?: string | null;
  error?: string | null;
  onDismissError?: () => void;
  onRefresh: () => void;
  onCreateSession: () => void;
  onSelectSession: (sessionId: string) => void;
  onOpenInChat: (sessionId: string) => void;
  onSwitchSessionModel?: (
    sessionId: string,
    model: string,
  ) => Promise<SetSessionModelResponse | null>;
  onCompactSession?: (sessionId: string) => Promise<CompactSessionResponse | null>;
  onUndoSession?: (sessionId: string) => Promise<UndoSessionResponse | null>;
  onForkSession?: (sessionId: string) => Promise<unknown>;
  onDeleteSession?: (sessionId: string) => Promise<unknown>;
}

export function SessionsView({
  sessions,
  activeSessionId,
  messages,
  loadingSessions,
  loadingHistory,
  compactingSessionId = null,
  undoingSessionId = null,
  sessionActionPending = false,
  connectionState = "disconnected",
  availableModels = [],
  selectedModel = "",
  managedLocked = false,
  managedLockMessage = null,
  error = null,
  onDismissError,
  onRefresh,
  onCreateSession,
  onSelectSession,
  onOpenInChat,
  onSwitchSessionModel,
  onCompactSession,
  onUndoSession,
  onForkSession,
  onDeleteSession,
}: SessionsViewProps): React.JSX.Element {
  const activeModel = selectedModel || availableModels[0] || "";
  const [query, setQuery] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [confirmUndoSessionId, setConfirmUndoSessionId] = useState<string | null>(null);
  const [busySessionId, setBusySessionId] = useState<string | null>(null);
  const [localActionPending, setLocalActionPending] = useState<"compact" | "undo" | null>(null);
  const [actionFeedback, setActionFeedback] = useState<{
    kind: "success" | "error";
    text: string;
    fallback?: boolean;
  } | null>(null);
  const [modelInput, setModelInput] = useState(activeModel);
  const [switchingModel, setSwitchingModel] = useState(false);
  const [modelFeedback, setModelFeedback] = useState<{
    kind: "success" | "error";
    text: string;
    fallback?: boolean;
  } | null>(null);
  const modelSwitchSeqRef = useRef(0);
  const actionSeqRef = useRef(0);
  const actionPendingRef = useRef(false);
  const searchId = useId();
  const modelInputId = useId();
  const modelHelpId = useId();
  const modelListId = useId();

  const isConnected = connectionState === "connected";
  const prevGuardRef = useRef({ activeSessionId, isConnected, managedLocked, activeModel });
  useEffect(() => {
    const prev = prevGuardRef.current;
    prevGuardRef.current = { activeSessionId, isConnected, managedLocked, activeModel };
    const contextChanged =
      prev.activeSessionId !== activeSessionId ||
      prev.isConnected !== isConnected ||
      prev.managedLocked !== managedLocked;
    if (contextChanged) {
      setConfirmDeleteId(null);
      setConfirmUndoSessionId(null);
      actionSeqRef.current += 1;
      actionPendingRef.current = false;
      setLocalActionPending(null);
      setActionFeedback(null);
      modelSwitchSeqRef.current += 1;
      setSwitchingModel(false);
      setModelFeedback(null);
    }
    if (contextChanged || prev.activeModel !== activeModel) {
      setModelInput(activeModel);
    }
  }, [activeSessionId, isConnected, managedLocked, activeModel]);

  const normalizedQuery = query.trim().toLowerCase();
  const filtered = sessions.filter((session) => {
    if (!normalizedQuery) {
      return true;
    }
    return (
      session.title.toLowerCase().includes(normalizedQuery) ||
      session.id.toLowerCase().includes(normalizedQuery) ||
      session.platform.toLowerCase().includes(normalizedQuery) ||
      session.model.toLowerCase().includes(normalizedQuery)
    );
  });

  const activeSession = sessions.find((item) => item.id === activeSessionId) ?? null;
  const isActiveLocalDraft = activeSession?.id.startsWith("local-") ?? false;
  const isActionPending =
    sessionActionPending ||
    localActionPending !== null ||
    compactingSessionId !== null ||
    undoingSessionId !== null;
  const isCompactingActive =
    localActionPending === "compact" ||
    (activeSession !== null && compactingSessionId === activeSession.id);
  const isUndoingActive =
    localActionPending === "undo" ||
    (activeSession !== null && undoingSessionId === activeSession.id);
  const confirmingUndo = activeSession !== null && confirmUndoSessionId === activeSession.id;
  const sessionActionsDisabled =
    !activeSession || !isConnected || managedLocked || isActionPending || isActiveLocalDraft;
  const modelSwitcherDisabled =
    !activeSession ||
    !isConnected ||
    managedLocked ||
    switchingModel ||
    isActiveLocalDraft ||
    !onSwitchSessionModel;

  const handleCompact = async (sessionId: string): Promise<void> => {
    if (
      !onCompactSession ||
      !isConnected ||
      managedLocked ||
      sessionId.startsWith("local-") ||
      isActionPending ||
      actionPendingRef.current
    ) {
      return;
    }
    actionSeqRef.current += 1;
    const reqSeq = actionSeqRef.current;
    actionPendingRef.current = true;
    setConfirmUndoSessionId(null);
    setLocalActionPending("compact");
    setActionFeedback(null);
    try {
      const result = await onCompactSession(sessionId);
      if (actionSeqRef.current !== reqSeq) {
        return;
      }
      if (result !== null) {
        setActionFeedback({
          kind: "success",
          text: result.compressed
            ? `Compacted: ${result.before_messages} → ${result.after_messages} messages`
            : `Already compact (${result.after_messages} messages)`,
        });
      } else {
        setActionFeedback({
          kind: "error",
          text: "Failed to compact session.",
          fallback: true,
        });
      }
    } catch (err) {
      if (actionSeqRef.current !== reqSeq) {
        return;
      }
      setActionFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to compact session.",
      });
    } finally {
      if (actionSeqRef.current === reqSeq) {
        actionPendingRef.current = false;
        setLocalActionPending(null);
      }
    }
  };

  const handleConfirmUndo = async (sessionId: string): Promise<void> => {
    if (
      !onUndoSession ||
      !isConnected ||
      managedLocked ||
      sessionId.startsWith("local-") ||
      isActionPending ||
      actionPendingRef.current
    ) {
      return;
    }
    actionSeqRef.current += 1;
    const reqSeq = actionSeqRef.current;
    actionPendingRef.current = true;
    setLocalActionPending("undo");
    setActionFeedback(null);
    try {
      const result = await onUndoSession(sessionId);
      if (actionSeqRef.current !== reqSeq) {
        return;
      }
      if (result !== null) {
        setActionFeedback({
          kind: "success",
          text:
            result.restored && result.turn !== null
              ? `Restored checkpoint at turn ${result.turn}`
              : "No checkpoints available to restore",
        });
      } else {
        setActionFeedback({
          kind: "error",
          text: "Failed to undo session.",
          fallback: true,
        });
      }
    } catch (err) {
      if (actionSeqRef.current !== reqSeq) {
        return;
      }
      setActionFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to undo session.",
      });
    } finally {
      if (actionSeqRef.current === reqSeq) {
        actionPendingRef.current = false;
        setLocalActionPending(null);
        setConfirmUndoSessionId((prev) => (prev === sessionId ? null : prev));
      }
    }
  };

  const handleModelSubmit = async (event: React.FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (!activeSession || modelSwitcherDisabled || !onSwitchSessionModel) {
      return;
    }
    const validationError = validateModelName(modelInput);
    if (validationError) {
      setModelFeedback({ kind: "error", text: validationError });
      return;
    }
    const trimmed = modelInput.trim();
    const targetSessionId = activeSession.id;
    modelSwitchSeqRef.current += 1;
    const reqSeq = modelSwitchSeqRef.current;
    setSwitchingModel(true);
    setModelFeedback(null);
    try {
      const result = await onSwitchSessionModel(targetSessionId, trimmed);
      if (modelSwitchSeqRef.current !== reqSeq) {
        return;
      }
      if (result !== null) {
        setModelInput(result.model);
        setModelFeedback({
          kind: "success",
          text: `Active model switched to ${result.model} (scope: "${result.scope}").`,
        });
      } else {
        setModelFeedback({
          kind: "error",
          text: "Failed to switch active model.",
          fallback: true,
        });
      }
    } catch (err) {
      if (modelSwitchSeqRef.current !== reqSeq) {
        return;
      }
      setModelFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to switch active model.",
      });
    } finally {
      if (modelSwitchSeqRef.current === reqSeq) {
        setSwitchingModel(false);
      }
    }
  };

  const handleFork = async (sessionId: string): Promise<void> => {
    if (!onForkSession || !isConnected || managedLocked) {
      return;
    }
    setBusySessionId(sessionId);
    setConfirmDeleteId(null);
    try {
      await onForkSession(sessionId);
    } finally {
      setBusySessionId((prev) => (prev === sessionId ? null : prev));
    }
  };

  const handleConfirmDelete = async (sessionId: string): Promise<void> => {
    if (!onDeleteSession || !isConnected || managedLocked) {
      return;
    }
    setBusySessionId(sessionId);
    try {
      await onDeleteSession(sessionId);
    } finally {
      setBusySessionId((prev) => (prev === sessionId ? null : prev));
      setConfirmDeleteId((prev) => (prev === sessionId ? null : prev));
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col gap-4">
      {managedLocked ? (
        <Alert
          description={
            managedLockMessage ??
            "This Hermes installation is managed and read-only. Session mutations are disabled."
          }
          title="Managed installation (read-only)"
          tone="warning"
        />
      ) : null}

      {error && (!managedLocked || error !== managedLockMessage) ? (
        <Alert description={error} onDismiss={onDismissError} tone="danger" />
      ) : null}

      <div className="grid min-h-0 flex-1 gap-4 lg:grid-cols-[340px_minmax(0,1fr)]">
        <Card className="flex min-h-0 flex-col" surface="surface">
          <CardHeader className="space-y-3 pb-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="m-0 text-base font-semibold tracking-tight text-content">Sessions</h2>
              <div className="flex items-center gap-1.5">
                <Button
                  aria-label="Refresh sessions"
                  disabled={loadingSessions}
                  leftIcon={
                    <RefreshCw
                      aria-hidden="true"
                      className={`h-3.5 w-3.5 ${loadingSessions ? "animate-spin" : ""}`}
                    />
                  }
                  onClick={onRefresh}
                  size="sm"
                  type="button"
                  variant="secondary"
                >
                  Refresh
                </Button>
                <Button
                  disabled={isConnected && managedLocked}
                  leftIcon={<Plus aria-hidden="true" className="h-3.5 w-3.5" />}
                  onClick={onCreateSession}
                  size="sm"
                  type="button"
                  variant="primary"
                >
                  New
                </Button>
              </div>
            </div>

            <div>
              <label className="sr-only" htmlFor={searchId}>
                Filter sessions
              </label>
              <div className="relative">
                <Search
                  aria-hidden="true"
                  className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-content-muted"
                />
                <input
                  className="w-full rounded-md border border-line-subtle bg-inset py-1.5 pr-3 pl-8 text-xs text-content placeholder:text-content-muted"
                  id={searchId}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="Search title, ID, platform, or model…"
                  type="search"
                  value={query}
                />
              </div>
            </div>
          </CardHeader>

          <CardContent className="hermes-scroll flex-1 space-y-2 overflow-y-auto pt-0">
            {filtered.length === 0 ? (
              <div className="rounded-lg border border-dashed border-line-subtle p-6 text-center text-xs text-content-muted">
                {query.trim()
                  ? "No sessions match your filter."
                  : "No persisted gateway sessions yet. Click New to create one."}
              </div>
            ) : (
              filtered.map((session) => {
                const selected = session.id === activeSessionId;
                const totalTokens =
                  (session.usage?.input_tokens ?? 0) + (session.usage?.output_tokens ?? 0);
                const isLocalDraft = session.id.startsWith("local-");
                const isBusy = busySessionId === session.id;
                const actionsDisabled = !isConnected || managedLocked || isBusy || isLocalDraft;
                const confirmingDelete = confirmDeleteId === session.id;

                return (
                  <div
                    className={`rounded-lg border p-3 transition-colors ${
                      selected
                        ? "border-accent bg-accent-tint"
                        : "border-line-subtle bg-inset/60 hover:border-line-control hover:bg-elevated"
                    }`}
                    key={session.id}
                  >
                    <button
                      aria-current={selected ? "true" : undefined}
                      className="w-full cursor-pointer border-0 bg-transparent p-0 text-left"
                      onClick={() => {
                        setConfirmDeleteId(null);
                        setConfirmUndoSessionId(null);
                        setActionFeedback(null);
                        onSelectSession(session.id);
                      }}
                      type="button"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <span className="truncate text-sm font-semibold text-content">
                          {session.title}
                        </span>
                        <Badge tone={selected ? "accent" : "neutral"}>{session.platform}</Badge>
                      </div>
                      <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px] text-content-muted">
                        <code>{session.id.slice(0, 12)}</code>
                        <span>·</span>
                        <span>{session.model}</span>
                        <span>·</span>
                        <span className="tabular-nums">{session.message_count} msgs</span>
                        {totalTokens > 0 ? (
                          <>
                            <span>·</span>
                            <span className="tabular-nums">{totalTokens.toLocaleString()} tok</span>
                          </>
                        ) : null}
                      </div>
                    </button>

                    <div className="mt-2 flex flex-wrap items-center gap-1.5 border-t border-line-subtle/70 pt-2">
                      {confirmingDelete ? (
                        <>
                          <Button
                            aria-label={`Confirm delete session ${session.title}`}
                            disabled={actionsDisabled || !onDeleteSession}
                            onClick={() => void handleConfirmDelete(session.id)}
                            size="sm"
                            type="button"
                            variant="danger"
                          >
                            Confirm delete
                          </Button>
                          <Button
                            disabled={isBusy}
                            onClick={() => setConfirmDeleteId(null)}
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
                            aria-label={`Fork session ${session.title}`}
                            disabled={actionsDisabled || !onForkSession}
                            leftIcon={<GitFork aria-hidden="true" className="h-3 w-3" />}
                            onClick={() => void handleFork(session.id)}
                            size="sm"
                            type="button"
                            variant="secondary"
                          >
                            Fork
                          </Button>
                          <Button
                            aria-label={`Delete session ${session.title}`}
                            disabled={actionsDisabled || !onDeleteSession}
                            leftIcon={<Trash2 aria-hidden="true" className="h-3 w-3" />}
                            onClick={() => setConfirmDeleteId(session.id)}
                            size="sm"
                            type="button"
                            variant="ghost"
                          >
                            Delete
                          </Button>
                        </>
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </CardContent>
        </Card>

        <Card className="flex min-h-0 flex-col" surface="surface">
          <CardHeader className="flex flex-row items-center justify-between gap-3 border-b border-line-subtle pb-3">
            <div className="min-w-0">
              <CardTitle className="truncate text-base">
                {activeSession ? activeSession.title : "Transcript Inspector"}
              </CardTitle>
              {activeSession ? (
                <p className="mt-1 mb-0 truncate text-xs text-content-muted">
                  ID <code>{activeSession.id}</code> · Provider {activeSession.provider} · Model{" "}
                  {activeSession.model} · CWD <code>{activeSession.cwd}</code>
                </p>
              ) : (
                <p className="mt-1 mb-0 text-xs text-content-muted">
                  Select a session on the left to inspect its stored transcript.
                </p>
              )}
            </div>
            {activeSession ? (
              <Button
                leftIcon={<MessageSquare aria-hidden="true" className="h-3.5 w-3.5" />}
                onClick={() => onOpenInChat(activeSession.id)}
                size="sm"
                type="button"
                variant="primary"
              >
                Open in Chat
              </Button>
            ) : null}
          </CardHeader>

          {activeSession ? (
            <div className="border-b border-line-subtle bg-inset/25 px-4 py-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-medium text-content-muted">Session actions</span>
                <div className="flex flex-wrap items-center gap-1.5">
                  <Button
                    aria-label={`Compact session ${activeSession.title}`}
                    disabled={sessionActionsDisabled || !onCompactSession}
                    leftIcon={<Minimize2 aria-hidden="true" className="h-3.5 w-3.5" />}
                    onClick={() => void handleCompact(activeSession.id)}
                    size="sm"
                    type="button"
                    variant="secondary"
                  >
                    {isCompactingActive ? "Compacting…" : "Compact"}
                  </Button>
                  {confirmingUndo ? (
                    <>
                      <Button
                        aria-label={`Confirm undo session ${activeSession.title}`}
                        disabled={sessionActionsDisabled || !onUndoSession}
                        onClick={() => void handleConfirmUndo(activeSession.id)}
                        size="sm"
                        type="button"
                        variant="danger"
                      >
                        {isUndoingActive ? "Undoing…" : "Confirm undo"}
                      </Button>
                      <Button
                        aria-label={`Cancel undo for session ${activeSession.title}`}
                        disabled={isActionPending}
                        onClick={() => setConfirmUndoSessionId(null)}
                        size="sm"
                        type="button"
                        variant="secondary"
                      >
                        Cancel
                      </Button>
                    </>
                  ) : (
                    <Button
                      aria-label={`Undo session ${activeSession.title}`}
                      disabled={sessionActionsDisabled || !onUndoSession}
                      leftIcon={<Undo2 aria-hidden="true" className="h-3.5 w-3.5" />}
                      onClick={() => {
                        setActionFeedback(null);
                        setConfirmUndoSessionId(activeSession.id);
                      }}
                      size="sm"
                      type="button"
                      variant="ghost"
                    >
                      {isUndoingActive ? "Undoing…" : "Undo"}
                    </Button>
                  )}
                </div>
              </div>
              {confirmingUndo ? (
                <p className="mt-1.5 mb-0 text-[11px] text-content-muted">
                  Restores workspace files to the latest checkpoint for this session.
                </p>
              ) : null}
              {actionFeedback && !(actionFeedback.fallback && error) ? (
                <p
                  className={`mt-1.5 mb-0 text-xs ${
                    actionFeedback.kind === "error" ? "text-status-danger-fg" : "text-status-ok-fg"
                  }`}
                  role={actionFeedback.kind === "error" ? "alert" : "status"}
                >
                  {actionFeedback.text}
                </p>
              ) : null}
            </div>
          ) : null}

          {activeSession ? (
            <form
              aria-label="Model switcher"
              className="border-b border-line-subtle bg-inset/40 px-4 py-3"
              noValidate
              onSubmit={(event) => void handleModelSubmit(event)}
            >
              <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
                <div className="min-w-0 flex-1">
                  <label
                    className="mb-1 block text-xs font-medium text-content"
                    htmlFor={modelInputId}
                  >
                    Active model
                  </label>
                  <input
                    aria-describedby={modelHelpId}
                    aria-invalid={modelFeedback?.kind === "error" ? true : undefined}
                    className="w-full rounded-md border border-line-control bg-inset px-2.5 py-1.5 text-xs text-content placeholder:text-content-muted disabled:cursor-not-allowed disabled:opacity-60"
                    disabled={modelSwitcherDisabled}
                    id={modelInputId}
                    list={availableModels.length > 0 ? modelListId : undefined}
                    maxLength={MAX_MODEL_NAME_BYTES}
                    onChange={(event) => {
                      setModelInput(event.target.value);
                      if (modelFeedback) {
                        setModelFeedback(null);
                      }
                    }}
                    placeholder={activeModel || "hermes"}
                    type="text"
                    value={modelInput}
                  />
                  {availableModels.length > 0 ? (
                    <datalist id={modelListId}>
                      {availableModels.map((modelId) => (
                        <option key={modelId} value={modelId} />
                      ))}
                    </datalist>
                  ) : null}
                </div>
                <Button
                  disabled={modelSwitcherDisabled}
                  size="sm"
                  type="submit"
                  variant="secondary"
                >
                  {switchingModel ? "Switching…" : "Switch model"}
                </Button>
              </div>
              <p className="mt-1.5 mb-0 text-[11px] text-content-muted" id={modelHelpId}>
                Applies to the shared agent (<code>scope: "agent"</code>) across all sessions.
                {isActiveLocalDraft ? " Unavailable for unsaved local drafts." : ""}
              </p>
              {modelFeedback && !(modelFeedback.fallback && error) ? (
                <p
                  className={`mt-1.5 mb-0 text-xs ${
                    modelFeedback.kind === "error" ? "text-status-danger-fg" : "text-status-ok-fg"
                  }`}
                  role={modelFeedback.kind === "error" ? "alert" : "status"}
                >
                  {modelFeedback.text}
                </p>
              ) : null}
            </form>
          ) : null}

          <CardContent className="hermes-scroll flex-1 space-y-3 overflow-y-auto pt-4">
            {loadingHistory ? (
              <p className="text-sm text-content-muted">Loading transcript…</p>
            ) : !activeSession ? (
              <div className="flex h-full min-h-[200px] flex-col items-center justify-center gap-2 text-center text-xs text-content-muted">
                <Clock aria-hidden="true" className="h-6 w-6 text-content-muted" />
                <p className="m-0">
                  Choose any session to review messages, reasoning, and tool calls.
                </p>
              </div>
            ) : messages.length === 0 ? (
              <p className="text-sm text-content-muted">This session has no stored messages yet.</p>
            ) : (
              messages.map((msg) => (
                <article
                  className="rounded-lg border border-line-subtle bg-inset p-3.5"
                  key={`${msg.role}-${msg.created_at}-${msg.tool_call_id ?? ""}-${msg.content.slice(0, 32)}`}
                >
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <Badge
                      tone={
                        msg.role === "user"
                          ? "accent"
                          : msg.role === "assistant"
                            ? "ok"
                            : msg.role === "tool"
                              ? "info"
                              : "neutral"
                      }
                    >
                      {msg.role}
                      {msg.name ? ` · ${msg.name}` : ""}
                    </Badge>
                    <time
                      className="tabular-nums text-[11px] text-content-muted"
                      dateTime={msg.created_at}
                    >
                      {new Date(msg.created_at).toLocaleString()}
                    </time>
                  </div>
                  <SafeMarkdown text={msg.content} />
                </article>
              ))
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
