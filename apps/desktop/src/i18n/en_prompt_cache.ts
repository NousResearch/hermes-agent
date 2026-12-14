import type { PromptCacheCopy } from './types_prompt_cache'

export const enPromptCache: PromptCacheCopy = {
  live: 'Cache live',
  cold: 'Cache cold',
  liveTitle: until =>
    `Prompt cache is live until ${until} — your next message reuses it, so it costs less and starts faster`,
  coldTitle: 'Prompt cache is cold — your next message re-processes the whole prompt at full price',
  toggle: 'Prompt cache',
  missHeading: 'Last cache miss',
  missNone: 'No cache miss in this chat yet.',
  missUnreported: "This provider doesn't report cache reads, so a miss can't be seen.",
  missCounts: (expected, surprises) => `Expected rebuilds: ${expected} · unexpected misses: ${surprises}`,
  missRecached: tokens => `~${tokens} tokens re-cached by unexpected misses`,
  missScope: 'This chat only: subagents and keep-alives are not counted.',
  missCause: {
    compaction: 'compaction',
    route_change: 'model or route switch',
    new_session: 'new chat',
    tools_changed: 'tool list changed',
    system_changed: 'system prompt changed',
    history_changed: 'earlier messages changed',
    effort_changed: 'reasoning effort changed',
    thinking_changed: 'thinking mode changed',
    expired: 'cache had expired',
    provider: 'provider dropped it'
  },
  missConfidence: {
    expected: 'expected',
    likely: 'likely',
    possible: 'possible',
    unknown: 'cause unknown'
  }
}
