import { bytesFromBase64, resampleLinear } from './live-pcm'
import { clearEchoReference, publishEchoReferenceBuffer } from './voice-reference-aec'

const OUTPUT_SAMPLE_RATE = 24_000

/** An assistant audio item as scheduled for playback: each chunk's start (play-context seconds) and length. */
interface ScheduledItem {
  id: string
  contentIndex: number
  chunks: Array<{ at: number; duration: number }>
}

/** Where a barge-in cuts one assistant item's stored audio (`conversation.item.truncate`). */
export interface HeardCut {
  audio_end_ms: number
  content_index: number
  item_id: string
}

/** Milliseconds of `item` heard by `now`: gaps between chunks (an underrun) are not audio. */
function heardMs(item: ScheduledItem, now: number): number {
  const seconds = item.chunks.reduce((sum, chunk) => sum + Math.min(Math.max(0, now - chunk.at), chunk.duration), 0)

  return Math.round(seconds * 1_000)
}

function itemEnd(item: ScheduledItem): number {
  const last = item.chunks.at(-1)

  return last ? last.at + last.duration : 0
}

/**
 * 24 kHz PCM16 playback of the assistant's audio, gapless back to back, with the accounting a barge-in
 * needs: which items are still scheduled and how much of each the user actually heard.
 */
export class RealtimePlayback {
  private context: null | AudioContext = null
  /** Every chunk plays through this, so the voice can be silenced at once without unscheduling. */
  private output: GainNode | null = null
  /** Play-context time the voice was silenced for a barge-in the server has not confirmed yet. */
  private silencedAt: null | number = null
  private playHead = 0
  private readonly playing = new Set<AudioBufferSourceNode>()
  /** Assistant audio items still scheduled, in play order (several when replies queue back to back). */
  private scheduled: ScheduledItem[] = []
  /** Items a barge-in cut: the rest of their audio still streaming in is never played. */
  private readonly cut = new Set<string>()
  private readonly onSpeakingChange: (speaking: boolean) => void

  constructor(onSpeakingChange: (speaking: boolean) => void) {
    this.onSpeakingChange = onSpeakingChange
  }

  /** Whether any of the voice's audio is playing (or scheduled to) right now. */
  get active(): boolean {
    return this.playing.size > 0
  }

  /** Queue one base64 PCM16 chunk of `itemId` after whatever is already scheduled. */
  play(b64: string, itemId: string, contentIndex: number): void {
    if (!b64 || typeof AudioContext === 'undefined' || this.cut.has(itemId)) {
      return
    }

    const context = (this.context ??= new AudioContext({ sampleRate: OUTPUT_SAMPLE_RATE }))

    if (!this.output) {
      this.output = context.createGain()
      this.output.connect(context.destination)
    }
    const bytes = bytesFromBase64(b64)
    const pcm = new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 2))
    const floats = new Float32Array(pcm.length)

    for (let i = 0; i < pcm.length; i += 1) {
      floats[i] = pcm[i] / 32_768
    }

    const samples = resampleLinear(floats, OUTPUT_SAMPLE_RATE, context.sampleRate)
    const buffer = context.createBuffer(1, samples.length, context.sampleRate)
    buffer.getChannelData(0).set(samples)
    const source = context.createBufferSource()
    source.buffer = buffer
    source.connect(this.output)
    const startAt = Math.max(context.currentTime + 0.02, this.playHead)
    this.playHead = startAt + buffer.duration
    this.schedule(itemId, contentIndex, startAt, buffer.duration, context.currentTime)
    this.playing.add(source)

    if (this.playing.size === 1) {
      this.onSpeakingChange(true)
    }

    source.onended = () => {
      this.playing.delete(source)

      if (this.playing.size === 0) {
        this.onSpeakingChange(false)
      }
    }

    source.start(startAt)
    publishEchoReferenceBuffer(buffer, Math.max(0, startAt - context.currentTime))
  }

  private schedule(itemId: string, contentIndex: number, at: number, duration: number, now: number): void {
    if (!itemId) {
      return
    }

    // Items already heard in full need no truncation, except the one this chunk continues after an
    // underrun: its heard prefix still counts toward where a barge-in cuts it. Silenced early, the
    // user heard only up to that moment, so an item unfinished then still needs its cut.
    const tail = this.scheduled.at(-1)
    const heardUpTo = this.silencedAt ?? now
    this.scheduled = this.scheduled.filter(item => itemEnd(item) > heardUpTo || (item === tail && item.id === itemId))
    const last = this.scheduled.at(-1)

    if (last?.id === itemId) {
      last.chunks.push({ at, duration })
    } else {
      this.scheduled.push({ chunks: [{ at, duration }], contentIndex, id: itemId })
    }
  }

  /** The user started talking over the voice (the mic's own reading): silence it now, ahead of the
   *  server's VAD. Returns false when nothing was playing. */
  silence(): boolean {
    if (!this.output || !this.context || this.playing.size === 0 || this.silencedAt !== null) {
      return false
    }

    this.output.gain.value = 0
    this.silencedAt = this.context.currentTime
    clearEchoReference()

    return true
  }

  /** It was not a barge-in after all (a cough, a door): let the voice be heard again. */
  unsilence(): void {
    this.silencedAt = null

    if (this.output) {
      this.output.gain.value = 1
    }
  }

  /** Each interrupted item cut at what was actually heard (zero for a queued item not yet started),
   *  so the model's context holds only what the user heard. Forgets the schedule. */
  cutAtHeard(): HeardCut[] {
    const items = this.scheduled
    const context = this.context
    this.scheduled = []
    // The server streams a reply faster than it plays: chunks of a cut item can still be on the way.
    items.forEach(item => this.cut.add(item.id))

    // Silenced early, the tail the user never heard may have finished playing (into silence) since.
    if (!context || (this.playing.size === 0 && this.silencedAt === null)) {
      return []
    }

    // Silenced early: the user heard up to that moment, not up to the server's confirmation.
    const now = this.silencedAt ?? context.currentTime

    return items
      .filter(item => now < itemEnd(item))
      .map(item => ({ audio_end_ms: heardMs(item, now), content_index: item.contentIndex, item_id: item.id }))
  }

  /** Stop everything queued locally (the user started talking, or the call ended). */
  flush(): void {
    const wasPlaying = this.playing.size > 0
    clearEchoReference()

    for (const source of this.playing) {
      source.onended = null

      try {
        source.stop()
      } catch {
        // already stopped
      }
    }

    this.playing.clear()
    this.playHead = 0
    this.scheduled = []
    this.unsilence()

    if (wasPlaying) {
      this.onSpeakingChange(false)
    }
  }

  close(): void {
    this.flush()
    void this.context?.close().catch(() => undefined)
    this.context = null
  }
}
