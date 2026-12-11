import type { LiveTranscriptFragment } from '@/lib/voice-live'

export const TRANSCRIPT_PUBLISH_MS = 100

// Older lines only feed delegation context, which reads a short recent window.
const MAX_LINES = 200

export interface TranscriptPacerOptions {
  publish: (fragment: LiveTranscriptFragment) => void
  setTimer(fn: () => void, ms: number): number
  clearTimer(id: number): void
  now: () => number
}

/** A transcript line with a stable id: ids only grow, so a consumer's cursor survives ring eviction. */
export interface LiveTranscriptLine extends LiveTranscriptFragment {
  id: number
}

interface Line extends LiveTranscriptLine {
  /** Chars of `text` already handed to `publish`. */
  publishedLength: number
  /** Start of the first not-yet-published delta. */
  pendingStartMs: number
}

/**
 * Gemini Live streams transcription in tiny deltas, many per 100 ms. Publishing
 * each one re-renders the captions per delta, so deltas coalesce into one line
 * per speaker turn and the growing line is published at most every 100 ms. A NEW
 * line publishes immediately (the caption should open without a 100 ms lag).
 * `publish` receives only the NEW text since the last publish (the hook appends
 * `fragment.text`), while `lines()` keeps whole lines for the bridge's context.
 */
export class LiveTranscriptPublishPacer {
  private readonly options: TranscriptPacerOptions
  private readonly originMs: number
  private readonly done: Line[] = []
  private current: Line | null = null
  private timer: null | number = null
  private nextId = 1

  constructor(options: TranscriptPacerOptions) {
    this.options = options
    this.originMs = options.now()
  }

  push(speaker: 'assistant' | 'user', delta: string) {
    if (!delta) {
      return
    }

    const at = this.options.now() - this.originMs

    if (this.current && this.current.speaker !== speaker) {
      this.endTurn()
    }

    if (this.current) {
      this.current.text += delta
      this.current.endMs = at
    } else {
      this.current = {
        endMs: at,
        id: this.nextId++,
        pendingStartMs: at,
        publishedLength: 0,
        speaker,
        startMs: at,
        text: delta
      }
      this.flush()

      return
    }

    this.schedule()
  }

  /** Publishes the open line now and closes it, so the next push starts a new line. */
  endTurn() {
    this.flush()

    if (this.current) {
      this.done.push(this.current)
      this.current = null

      if (this.done.length > MAX_LINES) {
        this.done.splice(0, this.done.length - MAX_LINES)
      }
    }
  }

  /** Publishes whatever is pending without closing the line (the trailing flush on close). */
  flush() {
    this.cancelTimer()

    const line = this.current

    if (!line || line.publishedLength >= line.text.length) {
      return
    }

    const text = line.text.slice(line.publishedLength)
    const startMs = line.pendingStartMs

    line.publishedLength = line.text.length
    line.pendingStartMs = line.endMs
    this.options.publish({ endMs: line.endMs, speaker: line.speaker, startMs, text })
  }

  /** Oldest first; `text` of the open line keeps growing under the same `id`. */
  lines(): LiveTranscriptLine[] {
    const all = this.current ? [...this.done, this.current] : this.done

    return all.map(({ endMs, id, speaker, startMs, text }) => ({ endMs, id, speaker, startMs, text }))
  }

  /** Drops the pending timer; unpublished text is NOT published (the owner is going away). */
  dispose() {
    this.cancelTimer()
  }

  private schedule() {
    if (this.timer !== null) {
      return
    }

    this.timer = this.options.setTimer(() => {
      this.timer = null
      this.flush()
    }, TRANSCRIPT_PUBLISH_MS)
  }

  private cancelTimer() {
    if (this.timer !== null) {
      this.options.clearTimer(this.timer)
      this.timer = null
    }
  }
}
