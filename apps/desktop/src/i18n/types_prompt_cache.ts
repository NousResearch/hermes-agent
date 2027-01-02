/** `agent/prompt_cache_lifecycle/miss.py`: what the last prompt-cache miss is blamed on, and how sure. */
export type PromptCacheMissCause =
  | "compaction"
  | "effort_changed"
  | "expired"
  | "history_changed"
  | "new_session"
  | "route_change"
  | "scope_changed"
  | "system_changed"
  | "thinking_changed"
  | "tools_changed"
  | "unexplained"
  | "upstream_changed";

export type PromptCacheMissConfidence =
  "expected" | "likely" | "possible" | "unknown";

/** The status bar's prompt-cache pill and its miss drilldown (`app/shell/prompt-cache-statusbar.tsx`). */
export interface PromptCacheCopy {
  live: string;
  cold: string;
  liveTitle: (until: string) => string;
  coldTitle: string;
  toggle: string;
  /** The pill's label and tooltip on a route whose cache window is unknown, once a reply was observed. */
  unknown: string;
  unknownTitle: string;
  /** Response-reported retention without a justified expiry estimate. */
  retentionUnknown: (retention: string, readTokens?: number) => string;
  /** Response-reported retention alongside an independently known cache state. */
  retentionKnown: (retention: string, readTokens?: number) => string;
  missHeading: string;
  missNone: string;
  /** The latest reply named no cache counter, while earlier misses stay counted. */
  missReplyUnreported: string;
  missUnreported: string;
  missCounts: (expected: number, surprises: number) => string;
  /** The last miss's provider-reported read and write. */
  missLastTokens: (read: string, written: string) => string;
  /** Stands in for a write count the reply did not name (unknown, never a reported zero). */
  missWriteUnknown: string;
  /** What the provider reported writing on unexpected misses, kept apart from Hermes' estimate below. */
  missWritten: (tokens: string) => string;
  missRecached: (tokens: string) => string;
  scopeMain: string;
  scopeChild: string;
  /** Subagents' misses folded into the chat they work for. */
  missChildren: (expected: number, surprises: number) => string;
  missCause: Record<PromptCacheMissCause, string>;
  missConfidence: Record<PromptCacheMissConfidence, string>;
}
