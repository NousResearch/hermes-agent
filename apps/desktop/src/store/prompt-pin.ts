import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'

import { type Codec, persistentAtom } from '@/lib/persisted'

import { $portalShell } from './shell-variant'

// Only an explicit 'false' unpins: a missing or foreign value keeps the default (pinned).
const pinnedCodec: Codec<boolean> = { decode: raw => raw !== 'false', encode: value => String(value) }

/** Whether a prompt pins to the top of the transcript while its reply scrolls under it. On by
 *  default. The prompt's own pin button (thread/user-message.tsx) and the Appearance setting flip
 *  it. Stored in this renderer's localStorage, so it is per app/browser origin: not a machine-wide
 *  UI preference (`lib/ui-preferences/keys.ts` does not list it), so unpinning on a phone leaves the
 *  desktop app's prompts pinned, and not per Hermes profile. */
export const $promptPinned = persistentAtom('hermes.desktop.promptPinned', true, pinnedCodec)

/** What the transcript obeys. The button lives in the redesigned shell, so the classic shell keeps
 *  its pinned prompt whatever was chosen there. Unpinning only takes away stickiness and the
 *  sticky-prompt clip; the bubble's text clamp stays (thread/user-message.tsx,
 *  thread/use-sticky-prompt-clip.ts). */
export const $promptPinActive = computed([$promptPinned, $portalShell], (pinned, portal) => pinned || !portal)

export function usePromptPinActive(): boolean {
  return useStore($promptPinActive)
}

export function togglePromptPinned(): void {
  $promptPinned.set(!$promptPinned.get())
}

export function setPromptPinned(on: boolean): void {
  $promptPinned.set(on)
}
