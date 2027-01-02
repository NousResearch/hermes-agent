import type { PromptCacheCopy } from "./types_prompt_cache";

export const enPromptCache: PromptCacheCopy = {
  live: "Cache live",
  cold: "Cache cold",
  liveTitle: (until) =>
    `Prompt cache is live until ${until} — your next message reuses it, so it costs less and starts faster`,
  coldTitle:
    "Prompt cache is cold — your next message re-processes the whole prompt at full price",
  toggle: "Prompt cache",
  unknown: "Cache",
  unknownTitle:
    "This route doesn't say how long its prompt cache lasts — open for the last cache miss",
  retentionUnknown: (retention, readTokens) =>
    `${retention} retention reported; expiry unknown${readTokens == null ? " · cache reads not reported" : ` · last cache read: ${readTokens.toLocaleString()} tokens`}`,
  retentionKnown: (retention, readTokens) =>
    `${retention} retention reported${readTokens == null ? " · cache reads not reported" : ` · last cache read: ${readTokens.toLocaleString()} tokens`}`,
  missHeading: "Last cache miss",
  missNone: "No cache miss in this chat yet.",
  missReplyUnreported: "The latest reply didn't report cache reads.",
  missUnreported:
    "This provider doesn't report cache reads, so a miss can't be seen.",
  missCounts: (expected, surprises) =>
    `Expected rebuilds: ${expected} · unexpected misses: ${surprises}`,
  missLastTokens: (read, written) =>
    `Read ${read} · wrote ${written} tokens (provider-reported)`,
  missWriteUnknown: "not reported",
  missWritten: (tokens) =>
    `${tokens} tokens written by unexpected misses (provider-reported)`,
  missRecached: (tokens) =>
    `~${tokens} tokens not read from cache (Hermes estimate)`,
  scopeMain: "Scope: this chat. Keep-alives are not counted.",
  scopeChild: "Scope: this subagent. Keep-alives are not counted.",
  missChildren: (expected, surprises) =>
    `Subagents: ${expected} expected · ${surprises} unexpected`,
  missCause: {
    compaction: "compaction",
    route_change: "model or route switch",
    new_session: "new chat",
    tools_changed: "tool list changed",
    system_changed: "system prompt changed",
    history_changed: "earlier messages changed",
    effort_changed: "reasoning effort changed",
    thinking_changed: "thinking mode changed",
    expired: "cache had expired",
    upstream_changed: "another upstream served it",
    scope_changed: "cache scope changed",
    unexplained: "no change found on Hermes' side",
  },
  missConfidence: {
    expected: "expected",
    likely: "likely",
    possible: "possible",
    unknown: "cause unknown",
  },
};
