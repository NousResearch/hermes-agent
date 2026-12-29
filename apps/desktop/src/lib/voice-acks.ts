/**
 * Voice Chat filler lines (`voice.acks` in config.yaml): the acknowledgement said while the model
 * is quiet and the progress lines said while a tool runs, plus how long the loop waits before
 * each. The renderer's localized copy is the default for every slot; a non-empty
 * `voice.acks.lines.<slot>` list replaces that slot's wording. The resolved settings ride
 * `GET /api/audio/voice-config` (`speech/voice/client_config.py::acks_client_config`) and are
 * absent on older backends — then every helper here returns the localized copy and today's
 * timings.
 */

import { atom } from 'nanostores'

import { type VoiceAckKind, type VoiceAckTiming, VOICE_ACK_TIMING } from './voice-acknowledgement'
import type { VoiceProgressKind } from './voice-progress'

export interface VoiceAckLineSlots {
  /** quiet turn, no tool ("One moment.") */
  ack?: string[]
  /** local/shell tool running ("Working on it.") */
  ack_code?: string[]
  /** web tool running ("Checking that now.") */
  ack_web?: string[]
  /** words joined the running turn ("Got it, adding that.") */
  steer?: string[]
  /** progress lines per tool kind: [first, alternate] (one line repeats) */
  progress_code?: string[]
  progress_default?: string[]
  progress_read?: string[]
  progress_search?: string[]
}

export interface VoiceAcksConfig {
  enabled?: boolean
  delay_ms?: number
  progress_tool_ms?: number
  progress_every_ms?: number
  progress_quiet_ms?: number
  lines?: VoiceAckLineSlots
}

/** The subset of the localized `notifications.voice` copy these helpers read. */
export interface VoiceAckLocalizedCopy {
  ackCode: string
  ackDefault: string
  ackSteer: string
  ackWeb: string
  progressCode: string
  progressCodeLater: string
  progressDefault: string
  progressDefaultLater: string
  progressRead: string
  progressReadLater: string
  progressSearch: string
  progressSearchLater: string
}

/** The active call's resolved settings (`GET /api/audio/voice-config` → `acks`); undefined =
 *  the localized copy and built-in cadence. Read with `.get()` in callbacks (no mirrored refs). */
export const $voiceAcks = atom<VoiceAcksConfig | undefined>(undefined)

const cleanLines = (pool: unknown): string[] =>
  Array.isArray(pool)
    ? pool.map(line => (typeof line === 'string' ? line.trim() : '')).filter(line => line.length > 0)
    : []

/** The configured line for `slot`, else the renderer's own copy. */
const overrideLine = (pool: unknown, fallback: string): string => cleanLines(pool)[0] ?? fallback

/** The configured pair for a progress slot: [first, alternate] (a single line repeats). */
const overridePair = (pool: unknown, first: string, later: string): readonly [string, string] => {
  const lines = cleanLines(pool)

  return lines.length ? [lines[0], lines[1] ?? lines[0]] : [first, later]
}

/** False turns the whole acknowledgement/progress layer off for the call (silent turns). */
export function voiceAcksEnabled(acks?: VoiceAcksConfig): boolean {
  return acks?.enabled !== false
}

export function voiceAckTiming(acks?: VoiceAcksConfig): VoiceAckTiming {
  const pickMs = (value: unknown, fallback: number): number => {
    const ms = Number(value)

    return Number.isFinite(ms) && ms > 0 ? ms : fallback
  }

  return {
    ackDelayMs: pickMs(acks?.delay_ms, VOICE_ACK_TIMING.ackDelayMs),
    progressEveryMs: pickMs(acks?.progress_every_ms, VOICE_ACK_TIMING.progressEveryMs),
    progressQuietMs: pickMs(acks?.progress_quiet_ms, VOICE_ACK_TIMING.progressQuietMs),
    progressToolMs: pickMs(acks?.progress_tool_ms, VOICE_ACK_TIMING.progressToolMs)
  }
}

/** The acknowledgement line per ack kind (the one line said per turn). */
export function voiceAckCopy(
  copy: VoiceAckLocalizedCopy,
  acks?: VoiceAcksConfig
): Record<VoiceAckKind, string> {
  const lines = acks?.lines ?? {}

  return {
    code: overrideLine(lines.ack_code, copy.ackCode),
    default: overrideLine(lines.ack, copy.ackDefault),
    web: overrideLine(lines.ack_web, copy.ackWeb)
  }
}

/** The [first, alternate] progress line pair per tool kind. */
export function voiceProgressCopy(
  copy: VoiceAckLocalizedCopy,
  acks?: VoiceAcksConfig
): Record<VoiceProgressKind, readonly [string, string]> {
  const lines = acks?.lines ?? {}

  return {
    code: overridePair(lines.progress_code, copy.progressCode, copy.progressCodeLater),
    default: overridePair(lines.progress_default, copy.progressDefault, copy.progressDefaultLater),
    read: overridePair(lines.progress_read, copy.progressRead, copy.progressReadLater),
    search: overridePair(lines.progress_search, copy.progressSearch, copy.progressSearchLater)
  }
}

/** The line confirming words joined the running turn ("Got it, adding that."). */
export function voiceSteerCopy(copy: VoiceAckLocalizedCopy, acks?: VoiceAcksConfig): string {
  return overrideLine(acks?.lines?.steer, copy.ackSteer)
}

/** Every line the call may speak, deduplicated — the set the renderer pre-synthesizes. */
export function voiceAckLines(copy: VoiceAckLocalizedCopy, acks?: VoiceAcksConfig): string[] {
  const lines = [
    ...Object.values(voiceAckCopy(copy, acks)),
    ...Object.values(voiceProgressCopy(copy, acks)).flat(),
    voiceSteerCopy(copy, acks)
  ]

  return [...new Set(lines.filter(line => typeof line === 'string' && line.trim().length > 0))]
}
