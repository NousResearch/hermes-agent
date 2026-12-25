import type { PageSession } from '../lib/cdp.mjs'

export function classifyPair(
  pair: Element | null,
  options: { evidence: string[]; answer: string; userSelector: string }
): { shown: boolean; evidence: boolean; final: boolean }
/** The page expression that installs `window.__FIRST_PROGRESS__` (frames sampled per change and busy flip). */
export function recorder(baseTurns: number, options: { evidence: string[]; answer: string }): string
export function generationDoneAt(providerLog: string, turn: string): number | null
export function firstProgressRunId(): string
export function newChat(cdp: PageSession): Promise<unknown>
export function holdGate(
  answer: string,
  turnTag: string
): {
  state: { session: string | null; fired: boolean; firedAt: number | null; heldFrames: number }
  sent(data: unknown): void
  received(data: unknown): boolean
}
export function turnGap(timeline: Record<string, any>, withProviderLog: boolean): string | null
/** The `__PERF_DRIVE__` methods this scenario's page code calls. */
export const FIRST_PROGRESS_DRIVE: readonly string[]

declare const scenario: {
  name: string
  tier: string
  description: string
  run(cdp: PageSession, opts?: Record<string, unknown>): Promise<{ metrics: Record<string, unknown>; detail?: unknown }>
}
export default scenario
