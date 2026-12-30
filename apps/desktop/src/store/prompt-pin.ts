import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'

import { $widthClass } from '@/app/redesign/breakpoints'
import { type Codec, persistentAtom } from '@/lib/persisted'

import { $portalShell } from './shell-variant'

// Only an explicit 'true' or 'false' is a choice: a missing or foreign value stays `null`, so the
// width class decides (see `$promptPinActive`).
const pinnedCodec: Codec<boolean | null> = {
  decode: raw => (raw === 'true' ? true : raw === 'false' ? false : null),
  encode: value => (value === null ? null : String(value))
}

/** The user's explicit choice to pin prompts to the top of the transcript while their reply scrolls
 *  under them: `null` until they choose, so compact viewports start unpinned and wider ones pinned
 *  (`$promptPinActive`). The prompt's own pin button (thread/user-message.tsx) sets it. Stored in this
 *  renderer's localStorage, so it is per app/browser origin: not a machine-wide UI preference
 *  (`lib/ui-preferences/keys.ts` does not list it), so unpinning on a phone leaves the desktop
 *  app's prompts pinned, and not per Hermes profile. */
export const $promptPinned = persistentAtom<boolean | null>('hermes.desktop.promptPinned', null, pinnedCodec)

/** What the transcript obeys. The button lives in the redesigned shell, so the classic shell keeps
 *  its pinned prompt whatever was chosen there. Unset, a compact (< 640px) viewport leaves prompts
 *  unpinned — a pinned prompt takes most of the reply's room on a phone — and wider ones pin them.
 *  Unpinned, the prompt is not sticky, its clamp lifts and the sticky-prompt clip does not run
 *  (thread/user-message.tsx, thread/use-sticky-prompt-clip.ts). */
export const $promptPinActive = computed(
  [$promptPinned, $portalShell, $widthClass],
  (pinned, portal, width) => !portal || (pinned ?? width !== 'compact')
)

export function usePromptPinActive(): boolean {
  return useStore($promptPinActive)
}

/** Flips what the transcript currently obeys, so toggling from a compact default-unpinned prompt
 *  records an explicit pin and toggling again an explicit unpin. */
export function togglePromptPinned(): void {
  $promptPinned.set(!$promptPinActive.get())
}
