import { cutSpeechChunks, sanitizeTextForSpeech } from './speech-text'
import { markSpeechAudible } from './voice-audible-speech'
import {
  directPcmSampleRate,
  type DirectTtsConfig,
  directTtsStreamsPcm,
  streamSpeechClientDirect,
  synthesizeSpeechClientDirect,
  TtsProviderError
} from './voice-client-direct'
import type { SpeechStreamSession } from './voice-playback'

/**
 * Client-direct speech session: reply text → the profile's own TTS provider →
 * one AudioContext, with no gateway audio hop.
 *
 * - Pipelined: sentence N+1 (up to DIRECT_LOOKAHEAD ahead) is synthesized
 *   while N plays, and every chunk is scheduled back to back on the context
 *   clock, so there is no synthesis gap between sentences.
 * - Streaming where the wire supports it (OpenAI, ElevenLabs): raw PCM at the rate the endpoint
 *   reports (or `tts.openai.pcm_sample_rate`, else 24 kHz)
 *   is scheduled chunk by chunk, so a sentence starts on its first bytes.
 *   Other wires (and a host that refuses `pcm`) synthesize whole MP3s.
 * - The reply's first chunk may be a clause (speech-text.ts::cutSpeechChunks).
 */

export const DIRECT_LOOKAHEAD = 2

export interface DirectSpeechHost {
  /** The context the session speaks through, and how to cut and give it back (default: its own). */
  closeContext?: (context: AudioContext) => void
  openContext?: () => AudioContext
  /** Register the session's barge stop until it settles; returns the unregister. */
  track: (stop: () => void) => () => void
  /** The session's first audio is sounding now. */
  onFirstAudio: () => void
  /** Where the session's audio goes in `context` (its destination, through the talk-over mute). */
  output: (context: AudioContext) => AudioNode
  /** Speech in `context` sounds until `until` (its clock, seconds): what the mic's echo evidence reads. */
  sounding: (context: AudioContext, until: number) => void
  /** A synthesis request failed; the reply (or its rest) is not spoken. */
  onFailure: (error: unknown) => void
}

interface SpeechJob {
  buffers: AudioBuffer[]
  done: boolean
  error: unknown
  text: string
}

// A wire that answers `pcm` with one of these really cannot stream: speak MP3s instead.
const PCM_REFUSED_STATUSES = new Set([400, 404, 415, 422])

function pcmToBuffer(context: AudioContext, bytes: Uint8Array, sampleRate: number): AudioBuffer {
  const pcm = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2)
  const buffer = context.createBuffer(1, pcm.length, sampleRate)
  const channel = buffer.getChannelData(0)

  for (let index = 0; index < pcm.length; index += 1) {
    channel[index] = pcm[index] / 32_768
  }

  return buffer
}

/** Provider chunks are not sample-aligned: carry an odd byte into the next chunk. */
function alignPcm(carry: Uint8Array | null, chunk: Uint8Array): [Uint8Array, Uint8Array | null] {
  let bytes = chunk

  if (carry) {
    bytes = new Uint8Array(carry.length + chunk.length)
    bytes.set(carry)
    bytes.set(chunk, carry.length)
  }

  const usable = bytes.length - (bytes.length % 2)

  return [bytes.subarray(0, usable), usable < bytes.length ? bytes.slice(usable) : null]
}

export function openClientDirectSpeechSession(tts: DirectTtsConfig, host: DirectSpeechHost): SpeechStreamSession {
  const abort = new AbortController()
  const pendingTexts: string[] = []
  const jobs: SpeechJob[] = []
  const timers = new Set<number>()
  const audibleEnds = new Set<() => void>()
  let streamPcm = directTtsStreamsPcm(tts)
  let context: AudioContext | null = null
  let buffer = ''
  let chunksCut = 0
  let played = 0
  let nextStartAt = 0
  let started = false
  let finished = false
  let failed = false
  let settled = false
  let wake: (() => void) | null = null

  let settle: (value: 'done' | 'fallback') => void = () => undefined

  const notify = () => {
    const resolve = wake
    wake = null
    resolve?.()
  }

  const changed = () => new Promise<void>(resolve => (wake = resolve))

  const audio = (): AudioContext => {
    if (!context) {
      context = host.openContext?.() ?? new AudioContext()

      // A wake-word-started turn has no user gesture: resume a suspended context.
      if (context.state === 'suspended') {
        void context.resume().catch(() => undefined)
      }
    }

    return context
  }

  const at = (contextTime: number, fn: () => void) => {
    const delay = Math.max(0, (contextTime - (context?.currentTime ?? 0)) * 1_000)
    const timer = window.setTimeout(() => {
      timers.delete(timer)

      if (!settled) {
        fn()
      }
    }, delay)

    timers.add(timer)
  }

  const stop = () => settle(started ? 'done' : 'fallback')
  const untrack = host.track(stop)

  const done = new Promise<'done' | 'fallback'>(resolve => {
    settle = value => {
      if (settled) {
        return
      }

      settled = true
      untrack()
      abort.abort()
      timers.forEach(timer => window.clearTimeout(timer))
      timers.clear()
      audibleEnds.forEach(end => end())
      audibleEnds.clear()

      if (context && host.closeContext) {
        host.closeContext(context)
      } else {
        void context?.close().catch(() => undefined)
      }

      context = null
      notify()
      resolve(value)
    }
  })

  const synthesizePcm = async (job: SpeechJob) => {
    let carry: Uint8Array | null = null
    // A compatible server may stream another rate: played at 24 kHz it is the wrong speed and pitch.
    let sampleRate = directPcmSampleRate(tts)

    const stream = streamSpeechClientDirect(tts, job.text, abort.signal, rate => (sampleRate = rate))

    for await (const chunk of stream) {
      if (settled) {
        return
      }

      const [usable, rest] = alignPcm(carry, chunk)
      carry = rest

      if (usable.length) {
        job.buffers.push(pcmToBuffer(audio(), usable, sampleRate))
        notify()
      }
    }
  }

  const synthesizeMp3 = async (job: SpeechJob) => {
    const bytes = await synthesizeSpeechClientDirect(tts, job.text, abort.signal)

    if (!settled) {
      job.buffers.push(await audio().decodeAudioData(bytes))
    }
  }

  const runJob = async (job: SpeechJob) => {
    try {
      if (streamPcm) {
        try {
          await synthesizePcm(job)
        } catch (error) {
          const refused = error instanceof TtsProviderError && PCM_REFUSED_STATUSES.has(error.status)

          if (!refused || job.buffers.length > 0) {
            throw error
          }

          streamPcm = false
          await synthesizeMp3(job)
        }
      } else {
        await synthesizeMp3(job)
      }
    } catch (error) {
      job.error = error
    } finally {
      job.done = true
      notify()
    }
  }

  // Keep the sentence playing plus DIRECT_LOOKAHEAD more in synthesis.
  const launch = () => {
    while (!settled && !failed && pendingTexts.length > 0 && jobs.length - played <= DIRECT_LOOKAHEAD) {
      const job: SpeechJob = { buffers: [], done: false, error: null, text: pendingTexts.shift()! }
      jobs.push(job)
      void runJob(job)
    }

    notify()
  }

  const schedule = (buffer: AudioBuffer): [number, number] => {
    const ctx = audio()
    const source = ctx.createBufferSource()
    source.buffer = buffer
    source.connect(host.output(ctx))
    const startAt = Math.max(ctx.currentTime + 0.05, nextStartAt)
    source.start(startAt)
    nextStartAt = startAt + buffer.duration
    host.sounding(ctx, nextStartAt)

    return [startAt, nextStartAt]
  }

  // Schedules one job's chunks in order as they arrive; false when it failed.
  const playJob = async (job: SpeechJob): Promise<boolean> => {
    let firstStart: null | number = null

    for (let index = 0; !settled;) {
      if (index < job.buffers.length) {
        const [startAt] = schedule(job.buffers[index])
        index += 1

        if (firstStart === null) {
          firstStart = startAt

          if (!started) {
            started = true
            at(startAt, host.onFirstAudio)
          }
        }
      } else if (job.done) {
        break
      } else {
        await changed()
      }
    }

    if (firstStart !== null) {
      const endAt = nextStartAt

      at(firstStart, () => {
        const end = markSpeechAudible(job.text)
        audibleEnds.add(end)
        at(endAt, () => {
          audibleEnds.delete(end)
          end()
        })
      })
    }

    // The slot frees when this sentence's audio has played, not when it was scheduled.
    at(nextStartAt, () => {
      played += 1
      launch()
    })

    return !job.error
  }

  const play = async () => {
    for (let index = 0; !settled;) {
      if (index < jobs.length) {
        const ok = await playJob(jobs[index])
        index += 1

        if (!ok) {
          failed = true
          host.onFailure(jobs[index - 1].error)

          if (!started) {
            settle('fallback')

            return
          }

          break
        }
      } else if (finished && pendingTexts.length === 0) {
        break
      } else {
        await changed()
      }
    }

    // Everything scheduled has to drain before the reply counts as spoken.
    at(nextStartAt + 0.1, () => settle(started ? 'done' : 'fallback'))
  }

  const ingest = (flush: boolean) => {
    const cut = cutSpeechChunks(buffer, flush, tts.min_len, chunksCut === 0)
    buffer = cut.rest

    // Sanitize per chunk — markdown constructs can span delta boundaries, sentences can't.
    for (const sentence of cut.sentences) {
      const speakable = sanitizeTextForSpeech(sentence)

      if (speakable) {
        chunksCut += 1
        pendingTexts.push(speakable)
      }
    }

    launch()
  }

  void play()

  return {
    append: text => {
      if (text && !finished && !settled) {
        buffer += text
        ingest(false)
      }
    },
    flush: () => {
      if (!finished && !settled) {
        ingest(true)
      }
    },
    finish: () => {
      if (!finished && !settled) {
        finished = true
        ingest(true)
      }
    },
    done
  }
}
