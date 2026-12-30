// Per-turn Voice Chat latency marks, so a slow turn says which stage owned
// the gap: the end-of-turn hold, transcription, the hand-off to submit, the
// model's first text or the first audible audio. The listening half
// (voice-conversation-listener) and the speaking half (use-voice-conversation)
// mark the same turn object; a stage keeps its FIRST mark so a re-fired path
// cannot move it. A finished turn writes one `[voice-timing] …` line, which
// desktop.log keeps (electron/renderer-log.ts), and the last turns stay
// readable in memory through `recentVoiceTurnTimings()`.

export type VoiceTimingStage =
  | 'ack_play'
  | 'endpoint'
  | 'first_audio_play'
  | 'first_text_delta'
  | 'playback_end'
  | 'speech_end'
  | 'speech_start'
  | 'stt_final'
  | 'submit'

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

function ms(value: number): string {
  return `${Math.round(value)}ms`
}

function span(timing: VoiceTurnTiming, from: VoiceTimingStage, to: VoiceTimingStage): string {
  const start = timing.marks[from]
  const end = timing.marks[to]

  return start === undefined || end === undefined ? '-' : ms(end - start)
}

/** Header, the two headline spans, then every stage reached as ms from the
 *  end of the user's speech, in the order they happened. */
export function formatVoiceTurnTiming(timing: VoiceTurnTiming): string {
  const stages = (Object.entries(timing.marks) as [VoiceTimingStage, number][]).sort((a, b) => a[1] - b[1])
  const origin = timing.marks.speech_end ?? stages[0]?.[1] ?? 0

  return [
    `turn=${timing.turn}`,
    `stt=${timing.stt ?? '-'}`,
    `hold=${timing.holdMs === undefined ? '-' : ms(timing.holdMs)}`,
    `speech_end→submit=${span(timing, 'speech_end', 'submit')}`,
    `speech_end→first_audio=${span(timing, 'speech_end', 'first_audio_play')}`,
    ...stages.map(([stage, at]) => `${stage}=${ms(at - origin)}`)
  ].join(' ')
}

/** Record a finished turn and log its line once. A take that never closed on
 *  speech (an idle re-arm, a cancelled listen) is not a turn: no line. */
export function finishVoiceTurnTiming(timing: VoiceTurnTiming) {
  if (timing.marks.speech_end === undefined || ring.includes(timing)) {
    return
  }

  ring.push(timing)

  if (ring.length > RING_SIZE) {
    ring.shift()
  }

  // warn: the level desktop.log keeps for this prefix (electron/renderer-log.ts).
  console.warn(`[voice-timing] ${formatVoiceTurnTiming(timing)}`)
}

export function recentVoiceTurnTimings(): readonly VoiceTurnTiming[] {
  return ring
}

/** The conversation's current turn. A turn opens when the user's take closes
 *  and stays open through the spoken reply; opening the next one (or
 *  `finish`) logs the previous. Marks with no open turn are dropped. */
export interface VoiceTurnClock {
  begin: (timing?: VoiceTurnTiming) => VoiceTurnTiming
  mark: (stage: VoiceTimingStage) => void
  finish: () => void
}

export function createVoiceTurnClock(): VoiceTurnClock {
  let current: null | VoiceTurnTiming = null

  const finish = () => {
    if (current) {
      finishVoiceTurnTiming(current)
      current = null
    }
  }

  return {
    begin: (timing = beginVoiceTurnTiming()) => {
      if (current !== timing) {
        finish()
      }

      current = timing

      return timing
    },
    finish,
    mark: stage => {
      if (current) {
        markVoiceTiming(current, stage)
      }
    }
  }
}
