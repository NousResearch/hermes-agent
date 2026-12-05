/** Codex's opt-in large-context sibling (`gpt-6-sol` → `gpt-6-sol-900k`): a Hermes-side
 *  alias the backend synthesizes from the account catalog and strips before the wire. */
export const CONTEXT_VARIANT_SUFFIX = '-900k'

/** `872K` for a budget the account publishes; the suffix's own `900K` otherwise. */
export function contextBudgetLabel(tokens?: number | null): string {
  return tokens && Number.isSafeInteger(tokens) && tokens > 0 ? `${Math.round(tokens / 1000)}K` : '900K'
}
