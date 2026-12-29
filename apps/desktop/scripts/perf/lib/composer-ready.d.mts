import type { PageSession } from './cdp.mjs'

export interface ComposerReadiness {
  connected: boolean
  /** null when the page cannot tell (no perf probe). */
  sessionsSettled: boolean | null
  splash: string | null
  composer: boolean
  inert: boolean
  focused: boolean
  activeElement: string | null
}

/** The page expression that reads (and focuses) the composer; resolves to a ComposerReadiness. */
export function readinessProbe(composer: string): string

export function waitForComposerReady(
  cdp: PageSession,
  options?: { timeoutMs?: number; now?: () => number; pause?: (ms: number) => Promise<void> }
): Promise<unknown>

export function assertComposerHolds(cdp: PageSession, text: string): Promise<void>
