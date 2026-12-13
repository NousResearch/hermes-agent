import { Badge, Button, Card, CardContent, CardHeader, CardTitle } from "@madronis/react";
import { Clock, MessageSquare, Plus, RefreshCw, Search } from "lucide-react";
import type React from "react";
import { useId, useState } from "react";
import type { Message, SessionMetadata } from "@/api/types";
import { SafeMarkdown } from "@/components/SafeMarkdown";

export interface SessionsViewProps {
  sessions: SessionMetadata[];
  activeSessionId: string | null;
  messages: Message[];
  loadingSessions: boolean;
  loadingHistory: boolean;
  onRefresh: () => void;
  onCreateSession: () => void;
  onSelectSession: (sessionId: string) => void;
  onOpenInChat: (sessionId: string) => void;
}

export function SessionsView({
  sessions,
  activeSessionId,
  messages,
  loadingSessions,
  loadingHistory,
  onRefresh,
  onCreateSession,
  onSelectSession,
  onOpenInChat,
}: SessionsViewProps): React.JSX.Element {
  const [query, setQuery] = useState("");
  const searchId = useId();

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

  return (
    <div className="grid h-full min-h-0 gap-4 lg:grid-cols-[340px_minmax(0,1fr)]">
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
                variant="secondary"
              >
                Refresh
              </Button>
              <Button
                leftIcon={<Plus aria-hidden="true" className="h-3.5 w-3.5" />}
                onClick={onCreateSession}
                size="sm"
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
              return (
                <button
                  aria-current={selected ? "true" : undefined}
                  className={`w-full rounded-lg border p-3 text-left transition-colors ${
                    selected
                      ? "border-accent bg-accent-tint"
                      : "border-line-subtle bg-inset/60 hover:border-line-control hover:bg-elevated"
                  }`}
                  key={session.id}
                  onClick={() => onSelectSession(session.id)}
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
              variant="primary"
            >
              Open in Chat
            </Button>
          ) : null}
        </CardHeader>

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
  );
}
