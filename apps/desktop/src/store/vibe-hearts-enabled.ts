/**
 * Floating vibe hearts (affection burst on ily / <3 / good bot / thanks).
 *
 * On by default: that is today's always-on behavior. Settings → Appearance owns
 * the lever so hearts stay presentation-scoped (desktop AGENTS.md: state lives
 * with its authority). Distinct from Message Reactions, which are iMessage-style
 * tapbacks on message rows.
 */

import { persistentAtom } from '@/lib/persisted'

import { recordFeatureToggle } from './desktop-metrics'

const KEY = 'hermes.desktop.vibeHearts.v1'

// Absent key and anything other than "off" keep hearts on, matching the
// pre-toggle always-on default for existing installs.
export const $vibeHeartsEnabled = persistentAtom<boolean>(
  KEY,
  true,
  { decode: raw => raw !== 'off', encode: enabled => (enabled ? 'on' : 'off') },
  { follow: true }
)

export function setVibeHeartsEnabled(enabled: boolean): void {
  recordFeatureToggle('vibe_hearts', $vibeHeartsEnabled.get(), enabled)
  $vibeHeartsEnabled.set(enabled)
}
