import { atom } from 'nanostores'

import { persistStore } from '@/lib/persist-store'
import { chosenBoolean, persistBoolean, storedBoolean } from '@/lib/storage'
import { modeBound } from '@/store/interface-mode'
import type { HermesConfig } from '@/types/hermes'

const REASONING_COLLAPSED_BY_DEFAULT_STORAGE_KEY = 'hermes.desktop.reasoning.collapsedByDefault'

/** Desktop-local presentation preference; shared backend config must not be changed by a single window.
 *  Simple mode rests reasoning collapsed without touching this preference. On by default: a live
 *  thought is one line in the work log ("Thinking" plus its newest line), like every tool call beside it.
 *  A client that only ever stored the old default (off) follows the new one; a user's own pick stays. */
const $reasoningCollapsedByDefaultPref = atom(chosenBoolean(REASONING_COLLAPSED_BY_DEFAULT_STORAGE_KEY, true))

persistStore(
  $reasoningCollapsedByDefaultPref,
  (value, options) => persistBoolean(REASONING_COLLAPSED_BY_DEFAULT_STORAGE_KEY, value, options),
  true,
  // Another window's pick, not this client's old default: `chosenBoolean` could still read it as one.
  {
    key: REASONING_COLLAPSED_BY_DEFAULT_STORAGE_KEY,
    read: () => storedBoolean(REASONING_COLLAPSED_BY_DEFAULT_STORAGE_KEY, true)
  }
)

export const $reasoningCollapsedByDefault = modeBound(
  'reasoningCollapsedByDefault',
  $reasoningCollapsedByDefaultPref,
  value => $reasoningCollapsedByDefaultPref.set(value)
)

export function setReasoningCollapsedByDefault(value: boolean) {
  $reasoningCollapsedByDefault.set(value)
}

// Mirrors `display.show_reasoning` (Settings → Chat → Reasoning Blocks). On
// by default like DEFAULT_CONFIG; a quoted "false" in config.yaml still
// means off (sibling: display-timestamps.ts).
export const $showReasoning = atom(true)

export function setShowReasoningFromConfig(value: unknown): void {
  $showReasoning.set(!(value === false || value === 'false' || value === 0))
}

/** The `display.show_reasoning` a local surface uses: a local session's `/reasoning show|hide` saves the
 *  per-platform `display.platforms.cli` key (the gateway's key for local sessions), which wins over the
 *  global one, as the gateway and the other local clients resolve it. */
export function localShowReasoning(display: HermesConfig['display']): boolean | string | undefined {
  return display?.platforms?.cli?.show_reasoning ?? display?.show_reasoning
}
