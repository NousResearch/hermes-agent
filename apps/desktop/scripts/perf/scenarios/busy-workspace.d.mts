import type { PageSession } from '../lib/cdp.mjs'

export function send(cdp: PageSession, text: string, options?: { readyTimeoutMs?: number }): Promise<void>
export function streamDoneAt(providerLog: string, turn: string): number | null
export function busyToken(mode: string): string
/** The background-writer line numbers visible in a terminal's text. */
export function writesShown(text: string): number[]
/** The page expression that samples each agent terminal through `__PERF_DRIVE__.readTerminals`. */
export const SAMPLE_TERMINALS: string
/** Reopen Review for `reviewCwd` the way ⌘G does, timed until `pendingFile` is listed. */
export function reopenReview(
  cdp: Pick<PageSession, 'eval'>,
  reviewCwd: string,
  pendingFile: string
): Promise<{ started: number; ended: number; ms: number }>
export function brokenState(mode: string, metrics: Record<string, any>): string[]
export function missingLoad(metrics: Record<string, any>): string[]
/** The `__PERF_DRIVE__` methods this scenario's page code calls. */
export const BUSY_WORKSPACE_DRIVE: readonly string[]

declare const scenario: {
  name: string
  tier: string
  description: string
  run(cdp: PageSession, opts?: Record<string, unknown>): Promise<{ metrics: Record<string, unknown>; detail?: unknown }>
}
export default scenario
