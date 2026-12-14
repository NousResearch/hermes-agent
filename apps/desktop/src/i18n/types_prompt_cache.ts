/** `agent/prompt_cache_lifecycle/miss.py`: what the last prompt-cache miss is blamed on, and how sure. */
export type PromptCacheMissCause =
  | 'compaction'
  | 'effort_changed'
  | 'expired'
  | 'history_changed'
  | 'new_session'
  | 'provider'
  | 'route_change'
  | 'system_changed'
  | 'thinking_changed'
  | 'tools_changed'

export type PromptCacheMissConfidence = 'expected' | 'likely' | 'possible' | 'unknown'

/** The status bar's prompt-cache pill and its miss drilldown (`app/shell/prompt-cache-statusbar.tsx`). */
export interface PromptCacheCopy {
  live: string
  cold: string
  liveTitle: (until: string) => string
  coldTitle: string
  toggle: string
  missHeading: string
  missNone: string
  missUnreported: string
  missCounts: (expected: number, surprises: number) => string
  missRecached: (tokens: string) => string
  missScope: string
  missCause: Record<PromptCacheMissCause, string>
  missConfidence: Record<PromptCacheMissConfidence, string>
}
