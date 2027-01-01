// Live STT for one spoken Voice Chat turn. Opened at speech onset with the
// shared mic's pre-roll (so the first syllable is in), fed PCM while the user
// talks, and finalized at end of turn with a bounded wait. `null` from
// finish() means "use the recorded clip": no wire, a socket error, a timeout,
// or an empty result for a take the meter says held speech.

import type { ResolvedOwner } from '@/hermes'
import { type DictationStreamSession, openDictationStream } from '@/lib/voice-stream'

/** How long end-of-turn waits for the final transcript before the batch path takes over. */
export const STREAM_FINAL_TIMEOUT_MS = 1_500

// Chunks held while the socket opens (~85 ms each at 48 kHz): ~5 s of speech.
const MAX_BUFFERED_CHUNKS = 64

export interface UtteranceStream {
  push: (chunk: ArrayBuffer) => void
  /** Latest partial transcript ('' before the first). */
  partial: () => string
  /** Partials only: never ends a turn early and never gives the final text. */
  preview: boolean
  /** `sent`: the user ended the take by hand. */
  finish: (timeoutMs?: number, sent?: boolean) => Promise<null | string>
  cancel: () => void
}

export interface UtteranceStreamOptions {
  owner: ResolvedOwner
  sampleRate: number
  preRoll?: readonly ArrayBuffer[]
  onPartial?: (text: string) => void
  open?: typeof openDictationStream
  /** Display-only partials (the host's re-transcribe preview): `finish()` is always null. */
  preview?: boolean
}

export function startUtteranceStream({
  owner,
  sampleRate,
  preRoll = [],
  onPartial,
  open = openDictationStream,
  preview = false
}: UtteranceStreamOptions): UtteranceStream {
  let session: DictationStreamSession | null = null
  let settled = false
  let cancelled = false
  let latest = ''
  let buffered: ArrayBuffer[] = [...preRoll]

  const opening = open(
    owner,
    sampleRate,
    text => {
      if (!cancelled) {
        latest = text
        onPartial?.(text)
      }
    },
    'conversation',
    preview
  )
    .catch(() => null)
    .then(opened => {
      settled = true

      if (cancelled) {
        opened?.cancel()

        return null
      }

      buffered.forEach(chunk => opened?.pushAudio(chunk))
      buffered = []
      session = opened

      return opened
    })

  const cancel = () => {
    cancelled = true
    buffered = []
    session?.cancel()
    session = null
  }

  const finalTranscript = async (sent: boolean) => {
    const opened = await opening

    if (!opened) {
      return null
    }

    return (await opened.stop(sent)) || null
  }

  return {
    push: chunk => {
      if (session) {
        session.pushAudio(chunk)
      } else if (!settled && !cancelled && buffered.length < MAX_BUFFERED_CHUNKS) {
        buffered.push(chunk)
      }
    },
    partial: () => latest,
    preview,
    finish: async (timeoutMs = STREAM_FINAL_TIMEOUT_MS, sent = false) => {
      if (cancelled || preview) {
        cancel()

        return null
      }

      let timer = 0

      const timeout = new Promise<null>(resolve => {
        timer = window.setTimeout(() => resolve(null), timeoutMs)
      })

      const result = await Promise.race([finalTranscript(sent).catch(() => null), timeout])
      window.clearTimeout(timer)

      if (result === null) {
        cancel()
      }

      return result
    },
    cancel
  }
}
