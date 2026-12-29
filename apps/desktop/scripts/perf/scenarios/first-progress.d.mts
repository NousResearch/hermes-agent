import type { PageSession } from '../lib/cdp.mjs'

export interface PaintedReply {
  message: string | null
  answers: boolean[]
  /** per part holding the answer: in the transcript viewport (true/false), or null when not established */
  visible?: (boolean | null)[]
}
export function classifyPair(
  pair: Element | null,
  options: {
    evidence: string[]
    answer: string
    userSelector: string
    assistantSelector: string
    replySelector: string
    inView?: ((el: Element, text: string) => boolean | null) | null
  }
): {
  shown: boolean
  /** some qualifying evidence text is mounted in the work */
  evidence: boolean
  /** with `inView`: some evidence marker's own text is on screen (true), none is (false), or not established (null) */
  evidenceSeen?: boolean | null
  replies: PaintedReply[]
}
/** The texts whose sight is evidence: the configured markers and always the answer itself. */
export function qualifyingMarkers(evidence: string[], answer: string): string[]
/** Whether this text inside `el` (the answer in a reply part, or an evidence marker) is on screen in its transcript viewport (null: not established). */
export function textInView(el: Element, text: string, viewportSelector: string, doc: Document): boolean | null
export interface TurnSegments {
  byMessage: Record<string, string[]>
  last: string | null
}
/** The turn's reply text segments keyed by `<tool calls before>.<ordinal after them>` from its messages' parts. */
export function turnSegments(parts: { id: string; parts: { kind: string; empty: boolean }[] }[] | null | undefined): TurnSegments
/** The segment keys a sample shows holding the answer (aligned from the start while working, from the end once settled). */
export function answerSegments(
  replies: PaintedReply[],
  segments: TurnSegments,
  working: boolean,
  which?: 'answer' | 'visible' | 'unknown'
): string[]
/** Frames' painted reply parts mapped to segments (latest structure per message) and marked final where they paint the settled final segment. */
export function attributeFinal<F extends { replies?: PaintedReply[]; working: boolean }>(
  frames: F[],
  finalSegment: string | null,
  byMessage: Record<string, string[]>
): (F & { answer: string[]; painted: boolean; final: boolean; unverified: boolean })[]
/** Why recorded frames cannot be measured for visibility (an unverifiable paint before the first seen one), or null. */
export function visibilityGap(frames: { final?: boolean; unverified?: boolean }[]): string | null
/** The measured turn's session (from its own prompt.submit) and, while that chat is in front, the one pair holding its tag. */
export function measuredTurn(
  tag: string,
  record: { submits: number; sessions: string[]; submissions?: string[] } | null | undefined,
  drive: { activeSession(): string | null },
  root: ParentNode,
  options: { pairSelector: string; userSelector: string }
): { bound: boolean; ambiguous: boolean; session: string | null; submission?: string | null; pair: Element | null }
/** The page expression that installs `window.__FIRST_PROGRESS__`: samples of the turn tagged `tag` only. */
export function recorder(tag: string, options: { evidence: string[]; answer: string }): string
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
