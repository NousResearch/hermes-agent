// Per-turn Voice Chat latency marks, so a slow turn says which stage owned
// the gap: the end-of-turn hold, transcription, or the hand-off to submit.
// One line per turn goes to desktop.log (`[voice-timing] …`); the last turns
// stay readable in memory through `recentVoiceTurnTimings()`.

export type VoiceTimingStage = 'endpoint' | 'speech_end' | 'speech_start' | 'stt_final' | 'submit'

export type VoiceSttPath = 'batch' | 'stream'

export interface VoiceTurnTiming {
  turn: number
  /** performance.now() per stage reached. */
  marks: Partial<Record<VoiceTimingStage, number>>
  /** End-of-turn hold that closed the take (ms). */
  holdMs?: number
  stt?: VoiceSttPath
}

const RING_SIZE = 32

const ring: VoiceTurnTiming[] = []
let nextTurn = 1

export function beginVoiceTurnTiming(): VoiceTurnTiming {
  return { marks: {}, turn: nextTurn++ }
}

export function markVoiceTiming(timing: VoiceTurnTiming, stage: VoiceTimingStage, at = performance.now()) {
  timing.marks[stage] ??= at
}

function span(timing: VoiceTurnTiming, from: VoiceTimingStage, to: VoiceTimingStage): string {
  const start = timing.marks[from]
  const end = timing.marks[to]

  return start === undefined || end === undefined ? '-' : `${Math.round(end - start)}ms`
}

export function formatVoiceTurnTiming(timing: VoiceTurnTiming): string {
  return [
    `turn=${timing.turn}`,
    `stt=${timing.stt ?? '-'}`,
    `hold=${timing.holdMs === undefined ? '-' : `${Math.round(timing.holdMs)}ms`}`,
    `speech_end→endpoint=${span(timing, 'speech_end', 'endpoint')}`,
    `endpoint→stt_final=${span(timing, 'endpoint', 'stt_final')}`,
    `stt_final→submit=${span(timing, 'stt_final', 'submit')}`,
    `speech_end→submit=${span(timing, 'speech_end', 'submit')}`
  ].join(' ')
}

/** Record a finished turn (submitted or dropped) and log its line once. */
export function finishVoiceTurnTiming(timing: VoiceTurnTiming) {
  if (ring.includes(timing)) {
    return
  }

  ring.push(timing)

  if (ring.length > RING_SIZE) {
    ring.shift()
  }

  // Diagnostics only: a missing or failing log bridge must never touch the turn.
  try {
    window.hermesDesktop?.logLine?.(`[voice-timing] ${formatVoiceTurnTiming(timing)}`)
  } catch {
    // ignore
  }
}

export function recentVoiceTurnTimings(): readonly VoiceTurnTiming[] {
  return ring
}
