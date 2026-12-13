import { Alert, Badge, Button, Card, CardContent, CardHeader } from "@madronis/react";
import {
  Bot,
  Brain,
  ChevronDown,
  ChevronRight,
  Compass,
  Plus,
  Send,
  Square,
  User,
  Wrench,
} from "lucide-react";
import type React from "react";
import { useId, useState } from "react";
import type {
  ConnectionState,
  LiveToolRun,
  Message,
  SessionMetadata,
  SubagentStatus,
} from "@/api/types";
import { SafeMarkdown } from "@/components/SafeMarkdown";
import { ToolExecutionCard } from "@/components/ToolExecutionCard";
import type { ChatTransportMode } from "@/state/useGatewayDashboard";

export interface ChatViewProps {
  connectionState: ConnectionState;
  sessions: SessionMetadata[];
  activeSessionId: string | null;
  messages: Message[];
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
  onSelectSession: (sessionId: string) => void;
  onCreateSession: () => void;
  onChangeTransport: (mode: ChatTransportMode) => void;
  onChangeModel: (model: string) => void;
  onSend: (prompt: string) => Promise<void>;
  onSteer: (instruction: string) => Promise<void>;
  onCancel: () => Promise<void>;
}

export function ChatView({
  connectionState,
  sessions,
  activeSessionId,
  messages,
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
  onSelectSession,
  onCreateSession,
  onChangeTransport,
  onChangeModel,
  onSend,
  onSteer,
  onCancel,
}: ChatViewProps): React.JSX.Element {
  const [promptInput, setPromptInput] = useState("");
  const [steerInput, setSteerInput] = useState("");
  const [reasoningOpen, setReasoningOpen] = useState(true);

  const sessionSelectId = useId();
  const transportSelectId = useId();
  const modelSelectId = useId();
  const promptInputId = useId();
  const steerInputId = useId();

  const visibleMessages = messages.filter((msg) => msg.role !== "system");

  const handleSubmit = async (event: React.FormEvent): Promise<void> => {
    event.preventDefault();
    const text = promptInput.trim();
    if (!text) {
      return;
    }
    setPromptInput("");
    await onSend(text);
  };

  const handleSteerSubmit = async (event: React.FormEvent): Promise<void> => {
    event.preventDefault();
    const text = steerInput.trim();
    if (!text) {
      return;
    }
    setSteerInput("");
    await onSteer(text);
  };

  const handlePromptKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>): void => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      const text = promptInput.trim();
      if (text) {
        setPromptInput("");
        void onSend(text);
      }
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col gap-4">
      <Card surface="surface">
        <CardHeader className="flex flex-col gap-3 pb-3 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <h2 className="m-0 text-base font-semibold tracking-tight text-content">
              Chat &amp; Live Stream
            </h2>
            <p className="mt-1 text-xs text-content-muted">
              Real-time Hermes JSON-RPC 2.0 streaming, reasoning traces, tool executions, and
              mid-turn controls.
            </p>
          </div>

          <div className="flex flex-wrap items-end gap-2">
            <div className="min-w-[170px]">
              <label
                className="mb-1 block text-[11px] font-medium text-content-muted"
                htmlFor={sessionSelectId}
              >
                Active Session
              </label>
              <select
                className="w-full rounded-md border border-line-subtle bg-inset px-2.5 py-1.5 text-xs text-content"
                id={sessionSelectId}
                onChange={(event) => onSelectSession(event.target.value)}
                value={activeSessionId ?? ""}
              >
                {sessions.length === 0 ? (
                  <option value="">New session on send</option>
                ) : (
                  sessions.map((session) => (
                    <option key={session.id} value={session.id}>
                      {session.title} ({session.id.slice(0, 8)})
                    </option>
                  ))
                )}
              </select>
            </div>

            <div className="min-w-[120px]">
              <label
                className="mb-1 block text-[11px] font-medium text-content-muted"
                htmlFor={modelSelectId}
              >
                Model
              </label>
              <select
                className="w-full rounded-md border border-line-subtle bg-inset px-2.5 py-1.5 text-xs text-content"
                id={modelSelectId}
                onChange={(event) => onChangeModel(event.target.value)}
                value={selectedModel}
              >
                {availableModels.map((model) => (
                  <option key={model} value={model}>
                    {model}
                  </option>
                ))}
              </select>
            </div>

            <div className="min-w-[130px]">
              <label
                className="mb-1 block text-[11px] font-medium text-content-muted"
                htmlFor={transportSelectId}
              >
                Transport
              </label>
              <select
                className="w-full rounded-md border border-line-subtle bg-inset px-2.5 py-1.5 text-xs text-content"
                id={transportSelectId}
                onChange={(event) => onChangeTransport(event.target.value as ChatTransportMode)}
                value={transportMode}
              >
                <option value="ws">WebSocket RPC</option>
                <option value="sse">HTTP SSE Stream</option>
                <option value="http">HTTP REST</option>
              </select>
            </div>

            <Button
              leftIcon={<Plus aria-hidden="true" className="h-3.5 w-3.5" />}
              onClick={onCreateSession}
              size="sm"
              variant="secondary"
            >
              New Session
            </Button>
          </div>
        </CardHeader>
      </Card>

      {statusBanner ? (
        <Alert
          description={statusBanner.message}
          tone={
            statusBanner.level === "error"
              ? "danger"
              : statusBanner.level === "warn"
                ? "warning"
                : "info"
          }
        />
      ) : null}

      {subagents.length > 0 ? (
        <section
          aria-label="Active subagents"
          className="flex flex-wrap items-center gap-2 rounded-lg border border-line-subtle bg-surface px-3 py-2"
        >
          <span className="text-xs font-medium text-content-muted">Subagents:</span>
          {subagents.map((sub) => (
            <Badge
              key={sub.childId}
              tone={sub.state === "completed" ? "ok" : sub.state === "failed" ? "danger" : "accent"}
            >
              {sub.label} · {sub.state}
            </Badge>
          ))}
        </section>
      ) : null}

      <section
        aria-label="Conversation transcript"
        aria-live="polite"
        className="hermes-scroll flex-1 space-y-3 overflow-y-auto rounded-xl border border-line-subtle bg-surface p-4"
      >
        {loadingHistory ? (
          <p className="text-sm text-content-muted">Loading session transcript…</p>
        ) : visibleMessages.length === 0 && !isTurnRunning && !streamText && !streamReasoning ? (
          <div className="flex h-full min-h-[200px] flex-col items-center justify-center gap-2 text-center">
            <span className="inline-flex h-11 w-11 items-center justify-center rounded-xl bg-accent-tint text-accent-text">
              <Bot aria-hidden="true" className="h-6 w-6" />
            </span>
            <h3 className="m-0 text-base font-semibold text-content">Ready for Hermes</h3>
            <p className="m-0 max-w-md text-xs text-content-muted">
              {connectionState === "connected"
                ? "Send a prompt below to stream live markdown responses, reasoning blocks, and tool executions."
                : "Gateway is currently offline. Connect in Settings or switch Transport to HTTP SSE against a running gateway."}
            </p>
          </div>
        ) : null}

        {visibleMessages.map((msg) => (
          <article
            className={
              msg.role === "user"
                ? "ml-auto max-w-3xl rounded-xl border border-accent-border/40 bg-accent-tint/50 p-3.5"
                : msg.role === "tool"
                  ? "max-w-3xl rounded-xl border border-line-subtle bg-inset p-3.5"
                  : "max-w-3xl rounded-xl border border-line-subtle bg-elevated p-4"
            }
            key={`${msg.role}-${msg.created_at}-${msg.tool_call_id ?? ""}-${msg.content.slice(0, 32)}`}
          >
            <div className="mb-2 flex items-center justify-between gap-2 text-xs text-content-muted">
              <span className="inline-flex items-center gap-1.5 font-semibold text-content">
                {msg.role === "user" ? (
                  <User aria-hidden="true" className="h-3.5 w-3.5 text-accent-text" />
                ) : msg.role === "tool" ? (
                  <Wrench aria-hidden="true" className="h-3.5 w-3.5 text-accent-text" />
                ) : (
                  <Bot aria-hidden="true" className="h-3.5 w-3.5 text-accent-text" />
                )}
                <span className="capitalize">
                  {msg.role === "tool" && msg.name ? `Tool: ${msg.name}` : msg.role}
                </span>
              </span>
              <time className="tabular-nums text-[11px]" dateTime={msg.created_at}>
                {new Date(msg.created_at).toLocaleTimeString([], {
                  hour: "2-digit",
                  minute: "2-digit",
                })}
              </time>
            </div>

            {msg.reasoning ? (
              <details className="mb-3 rounded-lg border border-line-subtle bg-inset px-3 py-2">
                <summary className="cursor-pointer text-xs font-medium text-accent-text">
                  Reasoning Trace
                </summary>
                <div className="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-content-muted">
                  {msg.reasoning}
                </div>
              </details>
            ) : null}

            <SafeMarkdown text={msg.content} />
          </article>
        ))}

        {isTurnRunning || streamText || streamReasoning || liveTools.length > 0 ? (
          <article
            aria-label="Live streaming assistant response"
            className="max-w-3xl space-y-3 rounded-xl border border-accent-border bg-elevated p-4"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-2 text-xs font-semibold text-content">
                <Bot aria-hidden="true" className="h-4 w-4 text-accent-text" />
                <span>Hermes</span>
                {isTurnRunning ? <Badge tone="accent">Streaming</Badge> : null}
              </span>
            </div>

            {streamReasoning ? (
              <div className="rounded-lg border border-line-subtle bg-inset p-3">
                <button
                  aria-expanded={reasoningOpen}
                  className="flex w-full items-center justify-between gap-2 text-left text-xs font-medium text-accent-text"
                  onClick={() => setReasoningOpen((prev) => !prev)}
                  type="button"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <Brain aria-hidden="true" className="h-3.5 w-3.5" />
                    <span>Reasoning</span>
                  </span>
                  {reasoningOpen ? (
                    <ChevronDown aria-hidden="true" className="h-3.5 w-3.5" />
                  ) : (
                    <ChevronRight aria-hidden="true" className="h-3.5 w-3.5" />
                  )}
                </button>
                {reasoningOpen ? (
                  <p className="mt-2 mb-0 whitespace-pre-wrap text-xs leading-relaxed text-content-muted">
                    {streamReasoning}
                  </p>
                ) : null}
              </div>
            ) : null}

            {liveTools.length > 0 ? (
              <div className="space-y-2">
                {liveTools.map((tool) => (
                  <ToolExecutionCard key={tool.callId} tool={tool} />
                ))}
              </div>
            ) : null}

            {streamText ? (
              <SafeMarkdown text={streamText} />
            ) : isTurnRunning ? (
              <p className="m-0 text-xs text-content-muted">Awaiting model output…</p>
            ) : null}
          </article>
        ) : null}
      </section>

      {isTurnRunning ? (
        <Card surface="elevated">
          <CardContent className="flex flex-col gap-2 pt-3 sm:flex-row sm:items-end">
            <form
              className="flex flex-1 flex-col gap-2 sm:flex-row sm:items-end"
              onSubmit={handleSteerSubmit}
            >
              <div className="flex-1">
                <label
                  className="mb-1 block text-xs font-medium text-content-secondary"
                  htmlFor={steerInputId}
                >
                  Mid-turn steering (/steer)
                </label>
                <input
                  className="w-full rounded-md border border-line-control bg-inset px-3 py-2 text-sm text-content placeholder:text-content-muted"
                  id={steerInputId}
                  onChange={(event) => setSteerInput(event.target.value)}
                  placeholder="Guide the running turn without cancelling…"
                  type="text"
                  value={steerInput}
                />
              </div>
              <Button
                disabled={!steerInput.trim()}
                leftIcon={<Compass aria-hidden="true" className="h-4 w-4" />}
                type="submit"
                variant="secondary"
              >
                Send /steer
              </Button>
            </form>
            <Button
              leftIcon={<Square aria-hidden="true" className="h-4 w-4" />}
              onClick={() => void onCancel()}
              variant="danger"
            >
              Cancel Turn
            </Button>
          </CardContent>
        </Card>
      ) : null}

      <form className="rounded-xl border border-line-subtle bg-surface p-3" onSubmit={handleSubmit}>
        <label className="sr-only" htmlFor={promptInputId}>
          Message Hermes
        </label>
        <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
          <textarea
            className="min-h-[64px] flex-1 resize-y rounded-lg border border-line-subtle bg-inset px-3 py-2 text-sm text-content placeholder:text-content-muted"
            id={promptInputId}
            onChange={(event) => setPromptInput(event.target.value)}
            onKeyDown={handlePromptKeyDown}
            placeholder={
              isTurnRunning
                ? "Type /steer guidance or /cancel while turn is active…"
                : "Ask Hermes anything… (Ctrl+Enter to send)"
            }
            rows={2}
            value={promptInput}
          />
          <Button
            disabled={!promptInput.trim()}
            leftIcon={<Send aria-hidden="true" className="h-4 w-4" />}
            type="submit"
            variant="primary"
          >
            {isTurnRunning ? "Steer" : "Send"}
          </Button>
        </div>
      </form>
    </div>
  );
}
