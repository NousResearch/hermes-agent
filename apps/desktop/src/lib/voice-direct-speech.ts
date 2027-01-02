import { openPcmContext, pcm16ToFloat32, PcmPlayer, type PlayedChunk } from './pcm-player'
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
import { isPlaybackPaused } from './voice-playback-output'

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
  /** The context the session speaks through, and how to end its sound there (default: its own context). */
  closePlayer?: (player: PcmPlayer, context: AudioContext) => void
  openContext?: (rate?: number) => AudioContext
  /** Register the session's barge stop until it settles; returns the unregister. */
  track: (stop: (dismissed?: boolean) => void) => () => void
  /** The session's first audio is sounding now. */
  onFirstAudio: () => void
  /** Where the session's audio goes in `context` (its destination, through the talk-over mute). */
  output: (context: AudioContext) => AudioNode
  /** Speech in `context` sounds until `until` (its clock, seconds): what the mic's echo evidence reads. */
  sounding: (context: AudioContext, until: number) => void
  /** A synthesis request failed; the reply (or its rest) is not spoken. */
  onFailure: (error: unknown) => void
}

interface PcmChunk {
  rate: number
  samples: Float32Array
}

interface SpeechJob {
  buffers: Array<AudioBuffer | PcmChunk>
  done: boolean
  error: unknown
  text: string
}

// A wire that answers `pcm` with one of these really cannot stream: speak MP3s instead.
const PCM_REFUSED_STATUSES = new Set([400, 404, 415, 422])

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
  const timers = new Set<ReturnType<typeof setTimeout>>()
  const audibleEnds = new Set<() => void>()
  let streamPcm = directTtsStreamsPcm(tts)
  let context: AudioContext | null = null
  let player: null | PcmPlayer = null
  let buffer = ''
  let chunksCut = 0
  let played = 0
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

  // Opened at the rate of the first audio: whole MP3s decode to the device's own.
  const audio = (rate?: number): AudioContext => {
    if (!context) {
      context = host.openContext?.(rate) ?? (rate ? openPcmContext(rate) : new AudioContext())
      player = new PcmPlayer(context, host.output(context))

      // A wake-word-started turn has no user gesture: resume a suspended context, unless a pause holds it.
      if (context.state === 'suspended' && !isPlaybackPaused()) {
        void context.resume().catch(() => undefined)
      }
    }

    return context
  }

  const at = (contextTime: number, fn: () => void) => {
    const delay = Math.max(context?.state === 'suspended' ? 100 : 0, (contextTime - (context?.currentTime ?? 0)) * 1_000)
    const timer = setTimeout(() => {
      timers.delete(timer)

      if (settled) {
        return
      }

      // Paused (voice-playback-output.ts): the audio clock stood still, so this is not due yet.
      if (context?.state === 'suspended' && context.currentTime < contextTime) {
        at(contextTime, fn)

        return
      }

      fn()
    }, delay)

    timers.add(timer)
  }

  const stop = (dismissed = false) => settle(started || dismissed ? 'done' : 'fallback')
  const untrack = host.track(stop)

  const done = new Promise<'done' | 'fallback'>(resolve => {
    settle = value => {
      if (settled) {
        return
      }

      settled = true
      untrack()
      abort.abort()
      timers.forEach(timer => clearTimeout(timer))
      timers.clear()
      audibleEnds.forEach(end => end())
      audibleEnds.clear()

      if (player && context && host.closePlayer) {
        host.closePlayer(player, context)
      } else {
        player?.close()
      }

      player = null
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
        job.buffers.push({ rate: sampleRate, samples: pcm16ToFloat32(usable) })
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

  const schedule = (chunk: AudioBuffer | PcmChunk): null | PlayedChunk => {
    const ctx = audio('rate' in chunk ? chunk.rate : undefined)
    const played = ('rate' in chunk ? player?.play(chunk.samples, chunk.rate) : player?.playBuffer(chunk)) ?? null

    if (played) {
      host.sounding(ctx, played.end)
    }

    return played
  }

  // Schedules one job's chunks in order as they arrive; false when it failed.
  const playJob = async (job: SpeechJob): Promise<boolean> => {
    let firstStart: null | number = null

    for (let index = 0; !settled;) {
      if (index < job.buffers.length) {
        const played = schedule(job.buffers[index])
        index += 1

        if (played && firstStart === null) {
          firstStart = played.at

          if (!started) {
            started = true
            at(played.at, host.onFirstAudio)
          }
        }
      } else if (job.done) {
        break
      } else {
        await changed()
      }
    }

    if (firstStart !== null) {
      const endAt = player?.end ?? 0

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
    at(player?.end ?? 0, () => {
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
    at((player?.end ?? 0) + 0.1, () => settle(started ? 'done' : 'fallback'))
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
