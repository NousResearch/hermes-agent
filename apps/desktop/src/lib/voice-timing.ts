/**
 * Per-turn latency marks for Voice Chat. A turn's stages (`speech_end`,
 * `submit`, `first_text_delta`, `first_audio_play`, ...) are stamped with
 * `performance.now()` into a small ring buffer keyed by turn id, so a live run
 * can say where the time went. `playback_end` closes the turn: one log line
 * with every stage as milliseconds from the turn's first mark.
 *
 * Both the listening half and the speaking half write here; a stage is kept
 * at its FIRST mark so a re-fired path cannot move it.
 */

const MAX_TURNS = 20
const END_STAGE = 'playback_end'

export interface VoiceTimingRecord {
  marks: Record<string, number>
  turnId: string
}

const records: VoiceTimingRecord[] = []

export function markVoiceTiming(turnId: string, stage: string): void {
  let record = records.find(entry => entry.turnId === turnId)

  if (!record) {
    record = { marks: {}, turnId }
    records.push(record)

    if (records.length > MAX_TURNS) {
      records.shift()
    }
  }

  if (stage in record.marks) {
    return
  }

  record.marks[stage] = performance.now()

  if (stage === END_STAGE) {
    // warn: the level desktop.log keeps for this prefix (electron/renderer-log.ts).
    console.warn(`[voice-timing] ${formatVoiceTiming(record)}`)
  }
}

/** The kept turns, oldest first (diagnostics and tests). */
export function voiceTimingRecords(): readonly VoiceTimingRecord[] {
  return records
}

function formatVoiceTiming(record: VoiceTimingRecord): string {
  const entries = Object.entries(record.marks).sort((a, b) => a[1] - b[1])
  const origin = entries[0]?.[1] ?? 0

  return `turn=${record.turnId} ${entries.map(([stage, at]) => `${stage}=${Math.round(at - origin)}ms`).join(' ')}`
}
