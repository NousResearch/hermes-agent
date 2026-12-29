/**
 * The spoken acknowledgement of a chained voice turn: when the model goes
 * quiet (a tool starts, or nothing is said for VOICE_ACK_DELAY_MS) before any
 * reply text exists, say one short localized line ("Checking that now.") so
 * the user hears the request was taken. At most once per turn, never once the
 * model has produced text of its own. The lines are pre-synthesized
 * (lib/voice-ack-cache.ts), so the line sounds as the gate fires.
 *
 * After a spoken acknowledgement, a tool that keeps running gets a progress
 * line for its kind ("Still researching, looking through sources now.",
 * lib/voice-progress.ts) once it has run VOICE_PROGRESS_TOOL_MS, and a turn that
 * stays quiet VOICE_PROGRESS_QUIET_MS (short tools with the model thinking
 * between them) gets one for the newest tool, at most one line per
 * VOICE_PROGRESS_EVERY_MS, until reply text arrives. A kind has two lines, so two
 * in a row are never the same words. A barge stops the watch; words that join
 * the running turn (`steered`) get a short "Got it, adding that." and resume it,
 * unless its reply is already speaking: the line would cut the reply.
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
/** A turn this long without a spoken line (and no reply text) gets one, whatever its tools did. */
export const VOICE_PROGRESS_QUIET_MS = 12_000

/** The four cadences above, as a value a call can override (`voice.acks` in config.yaml). */
export interface VoiceAckTiming {
  ackDelayMs: number
  progressEveryMs: number
  progressQuietMs: number
  progressToolMs: number
}

/** The built-in cadence: what a call runs with when `voice.acks` sets nothing. */
export const VOICE_ACK_TIMING: VoiceAckTiming = {
  ackDelayMs: VOICE_ACK_DELAY_MS,
  progressEveryMs: VOICE_PROGRESS_EVERY_MS,
  progressQuietMs: VOICE_PROGRESS_QUIET_MS,
  progressToolMs: VOICE_PROGRESS_TOOL_MS
}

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
  /** Speak a progress line, same contract as `speak`. `later`: the kind's second line, said when
   *  the last progress line was this kind's first. */
  speakProgress: (kind: VoiceProgressKind, later: boolean) => Promise<unknown>
  /** Speak the short line that confirms words joined the running turn ("Got it."). */
  speakSteer: () => Promise<unknown>
  /** Cadence overrides (`voice.acks`); omitted fields keep the built-in timings above. A function
   *  is read at each check, so settings that arrive after the gate is built still apply. */
  timing?: Partial<VoiceAckTiming> | (() => Partial<VoiceAckTiming> | undefined)
}

export interface VoiceAckGate {
  /** A voice turn was submitted: start watching for silence. `silent` (replies are not read
   *  aloud) decides at once, without speaking. */
  arm: (silent?: boolean) => void
  /** Reply text arrived or the user barged: decide now, without speaking (a playing ack finishes);
   *  no more progress lines until `steered`. */
  stopWatching: () => void
  /** The user's words joined the running turn: confirm them aloud and watch for progress again. */
  steered: () => void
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
  speakProgress,
  speakSteer,
  timing: timingOverride
}: VoiceAckGateOptions): VoiceAckGate {
  const timingNow = (): VoiceAckTiming => ({
    ...VOICE_ACK_TIMING,
    ...(typeof timingOverride === 'function' ? timingOverride() : timingOverride)
  })
  let phase: VoiceAckPhase = 'idle'
  let timer: null | number = null
  let armedAt = 0
  let playing: Promise<void> = Promise.resolve()
  let generation = 0
  // Progress lines: the tool being timed, since when, and when the last line was said (0: none).
  let progressTool: null | string = null
  let toolSince = 0
  let lastProgressAt = 0
  // When the last line (ack, progress, steer) was said, and the newest tool seen this turn.
  let lastLineAt = 0
  let lastTool: null | string = null
  // The last progress line said: its kind and whether it was the kind's second line.
  let lastLine: null | { kind: VoiceProgressKind; later: boolean } = null
  let progressPlaying = false
  let silent = false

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

  /** A line after the acknowledgement: queued behind whatever is playing, never overlapping it. */
  const fireLine = (say: () => Promise<unknown>) => {
    progressPlaying = true
    lastLineAt = performance.now()
    const line = say().then(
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
    const timing = timingNow()
    const tool = activeTool()
    const now = performance.now()

    if (tool !== progressTool) {
      progressTool = tool
      toolSince = now
    }

    lastTool = tool ?? lastTool

    if (hasReplyText()) {
      return false
    }

    const longTool = tool !== null && now - toolSince >= timing.progressToolMs
    const longQuiet = now - lastLineAt >= timing.progressQuietMs

    if (
      phase === 'played' &&
      !progressPlaying &&
      (longTool || longQuiet) &&
      (lastProgressAt === 0 || now - lastProgressAt >= timing.progressEveryMs)
    ) {
      lastProgressAt = now
      const kind = voiceProgressKind(tool ?? lastTool)
      const line = { kind, later: lastLine?.kind === kind && !lastLine.later }
      lastLine = line
      fireLine(() => speakProgress(line.kind, line.later))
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

    if (tool || performance.now() - armedAt >= timingNow().ackDelayMs) {
      lastLineAt = performance.now()
      fire(voiceAckKind(tool))
    }

    timer = window.setTimeout(check, VOICE_ACK_POLL_MS)
  }

  return {
    arm: (quiet = false) => {
      clearTimer()
      generation += 1
      armedAt = performance.now()
      progressTool = null
      lastTool = null
      lastLine = null
      lastProgressAt = 0
      silent = quiet
      setPhase(quiet ? 'skipped' : 'armed')

      if (!quiet) {
        timer = window.setTimeout(check, VOICE_ACK_POLL_MS)
      }
    },
    stopWatching: () => {
      clearTimer()

      if (phase === 'armed') {
        setPhase('skipped')
      }
    },
    steered: () => {
      // Reply text already exists: it is speaking (or about to), and a line now would cut it off.
      if (silent || phase === 'idle' || hasReplyText()) {
        return
      }

      clearTimer()
      generation += 1
      fireLine(speakSteer)
      setPhase('played')
      timer = window.setTimeout(check, VOICE_ACK_POLL_MS)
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
