/**
 * The spoken acknowledgement of a chained voice turn: when the model goes
 * quiet (a tool starts, or nothing is said for VOICE_ACK_DELAY_MS) before any
 * reply text exists, say one short localized line ("Checking that now.") so
 * the user hears the request was taken. At most once per turn, never once the
 * model has produced text of its own. The lines are pre-synthesized
 * (lib/voice-ack-cache.ts), so the line sounds as the gate fires.
 *
 * After a spoken acknowledgement, a tool that keeps running gets a progress
 * line for its kind ("Searching the web.", lib/voice-progress.ts) once it has
 * run VOICE_PROGRESS_TOOL_MS, at most one per VOICE_PROGRESS_EVERY_MS, until
 * reply text arrives or the user barges.
 */

import { type VoiceProgressKind, voiceProgressKind } from './voice-progress'

export type VoiceAckKind = 'code' | 'default' | 'web'

/** How long a voice turn may stay silent before it is acknowledged: with the endpoint hold
 *  and STT before it, the line lands about 1.8 s after the user stops talking. */
export const VOICE_ACK_DELAY_MS = 700

const VOICE_ACK_POLL_MS = 100

/** How long one tool must run, with no reply text yet, before its progress line. */
export const VOICE_PROGRESS_TOOL_MS = 4_000
/** At most one progress line per this interval. */
export const VOICE_PROGRESS_EVERY_MS = 10_000

// First match wins: local file and shell tools before the generic search/fetch words.
const TOOL_ACK_KINDS: ReadonlyArray<readonly [RegExp, VoiceAckKind]> = [
  [/^(web|browser)/, 'web'],
  [/^(terminal|execute_code|process|patch|write_file|read_file|search_files|code|shell|run)/, 'code'],
  [/search|fetch|extract|weather|news|http/, 'web']
]

export function voiceAckKind(toolName: null | string): VoiceAckKind {
  const name = (toolName ?? '').toLowerCase()

  return name ? (TOOL_ACK_KINDS.find(([pattern]) => pattern.test(name))?.[1] ?? 'default') : 'default'
}

/** `skipped`: decided without speaking (text came first, or the ack failed). */
export type VoiceAckPhase = 'armed' | 'idle' | 'played' | 'playing' | 'skipped'

export interface VoiceAckGateOptions {
  /** The tool running right now, if any. */
  activeTool: () => null | string
  /** The model already produced reply text this turn. */
  hasReplyText: () => boolean
  onPhase?: (phase: VoiceAckPhase) => void
  /** Speak the line; resolves when it finished (or was cut), rejects when it failed. */
  speak: (kind: VoiceAckKind) => Promise<unknown>
  /** Speak a progress line, same contract as `speak`. */
  speakProgress: (kind: VoiceProgressKind) => Promise<unknown>
}

export interface VoiceAckGate {
  /** A voice turn was submitted: start watching for silence. `silent` (replies are not read
   *  aloud) decides at once, without speaking. */
  arm: (silent?: boolean) => void
  /** Reply text arrived or the user barged: decide now, without speaking (a playing ack finishes);
   *  no more progress lines this turn. */
  stopWatching: () => void
  /** The turn is over (settled, ended): forget it. */
  reset: () => void
  phase: () => VoiceAckPhase
  /** Resolves once no acknowledgement or progress line is playing (the reply must not cut it off). */
  settled: () => Promise<void>
}

export function createVoiceAckGate({
  activeTool,
  hasReplyText,
  onPhase,
  speak,
  speakProgress
}: VoiceAckGateOptions): VoiceAckGate {
  let phase: VoiceAckPhase = 'idle'
  let timer: null | number = null
  let armedAt = 0
  let playing: Promise<void> = Promise.resolve()
  let generation = 0
  // Progress lines: the tool being timed, since when, and when the last line was said (0: none).
  let progressTool: null | string = null
  let toolSince = 0
  let lastProgressAt = 0
  let progressPlaying = false

  const setPhase = (next: VoiceAckPhase) => {
    if (phase !== next) {
      phase = next
      onPhase?.(next)
    }
  }

  const clearTimer = () => {
    if (timer !== null) {
      window.clearTimeout(timer)
      timer = null
    }
  }

  const fire = (kind: VoiceAckKind) => {
    const own = generation
    setPhase('playing')
    playing = speak(kind).then(
      () => {
        if (own === generation) {
          setPhase('played')
        }
      },
      () => {
        if (own === generation) {
          setPhase('skipped')
        }
      }
    )
  }

  const fireProgress = (kind: VoiceProgressKind) => {
    progressPlaying = true
    const line = speakProgress(kind).then(
      () => undefined,
      () => undefined
    )

    playing = playing.then(() => line)
    void line.then(() => {
      progressPlaying = false
    })
  }

  /** Watching after the acknowledgement: time the running tool, say its line when due. */
  const watchProgress = () => {
    const tool = activeTool()
    const now = performance.now()

    if (tool !== progressTool) {
      progressTool = tool
      toolSince = now
    }

    if (hasReplyText()) {
      return false
    }

    if (
      phase === 'played' &&
      tool &&
      !progressPlaying &&
      now - toolSince >= VOICE_PROGRESS_TOOL_MS &&
      (lastProgressAt === 0 || now - lastProgressAt >= VOICE_PROGRESS_EVERY_MS)
    ) {
      lastProgressAt = now
      fireProgress(voiceProgressKind(tool))
    }

    return true
  }

  const check = () => {
    timer = null

    if (phase === 'playing' || phase === 'played') {
      if (watchProgress()) {
        timer = window.setTimeout(check, VOICE_ACK_POLL_MS)
      }

      return
    }

    if (phase !== 'armed') {
      return
    }

    if (hasReplyText()) {
      setPhase('skipped')

      return
    }

    const tool = activeTool()

    if (tool || performance.now() - armedAt >= VOICE_ACK_DELAY_MS) {
      fire(voiceAckKind(tool))
    }

    timer = window.setTimeout(check, VOICE_ACK_POLL_MS)
  }

  return {
    arm: (silent = false) => {
      clearTimer()
      generation += 1
      armedAt = performance.now()
      progressTool = null
      lastProgressAt = 0
      setPhase(silent ? 'skipped' : 'armed')

      if (!silent) {
        timer = window.setTimeout(check, VOICE_ACK_POLL_MS)
      }
    },
    stopWatching: () => {
      clearTimer()

      if (phase === 'armed') {
        setPhase('skipped')
      }
    },
    reset: () => {
      clearTimer()
      generation += 1
      setPhase('idle')
    },
    phase: () => phase,
    settled: () => playing
  }
}
