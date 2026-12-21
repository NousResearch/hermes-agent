/**
 * What became of each piece of Hermes' answer handed to a live voice (`session.speak`).
 *
 * Every hand-off has one state: `handed` → `heard` (its reading started) | `unheard` (it timed out)
 * → `retried` once (the retry is a new hand-off, `retry: true`) → `heard` | `given-up`. Retry
 * eligibility, the "Not heard yet" context and a late-starting reading are all read off these
 * records. A transport that reports no readings gives no id: its hand-offs count as heard.
 */

export type HandOffState = 'given-up' | 'handed' | 'heard' | 'retried' | 'unheard'

export interface HandOff {
  content: string
  id: null | number
  /** The reply's ledger sentences it carries (the spoken ledger un-marks them for a retry). */
  sentences: string[]
  state: HandOffState
  /** This hand-off is a retry: if it times out too, it is given up. */
  retry: boolean
  /** Its sentences were un-marked in the spoken ledger, for the reply to hand them over again. */
  unmarked: boolean
}

export class LiveHandOffs {
  private records: HandOff[] = []
  /** The reply reads as stopped (Desktop Stop): delivery is paused, and no task counts as running. */
  paused = false
  /** The stopped reply's turn settled: main hands the call over there (its Stop ends the request),
   *  so the duplicate-request check no longer sees its request as running. */
  stopSettled = false
  /** The user spoke since the last hand-off: what the voice says next answers them, not that reading. */
  userSpoke = false
  // The settled reply's retry, waiting for a free floor (`retryEvery`).
  private retryTimer: null | number = null

  /** `speak` handed `content` (its id, when the transport has one). Sentences of hand-offs waiting
   *  for their retry that this one carries again make it their retry. */
  handed(id: null | number | void, content: string, sentences: string[] = []): HandOff {
    const waiting = this.waiting().filter(record => record.sentences.some(sentence => sentences.includes(sentence)))
    waiting.forEach(record => (record.state = 'retried'))
    const record: HandOff = {
      content,
      id: typeof id === 'number' ? id : null,
      retry: waiting.length > 0,
      sentences,
      state: typeof id === 'number' ? 'handed' : 'heard',
      unmarked: false
    }
    this.records.push(record)

    return record
  }

  /** The voice started reading these hand-offs. */
  heard(ids: readonly number[]): void {
    for (const record of this.records) {
      if (record.id !== null && ids.includes(record.id) && record.state === 'handed') {
        record.state = 'heard'
      }
    }
  }

  /** These hand-offs timed out unheard: the ones that get their one retry (a retry is given up). */
  unheard(ids: readonly number[]): HandOff[] {
    const retryable: HandOff[] = []

    for (const record of this.records) {
      if (record.id === null || !ids.includes(record.id) || record.state !== 'handed') {
        continue
      }

      record.state = record.retry ? 'given-up' : 'unheard'

      if (!record.retry) {
        retryable.push(record)
      }
    }

    return retryable
  }

  /** Timed out and waiting for their retry. */
  waiting(): HandOff[] {
    return this.records.filter(record => record.state === 'unheard')
  }

  /** Handed and neither heard nor timed out yet (in flight, or queued behind another reading). */
  get inFlight(): boolean {
    return this.records.some(record => record.state === 'handed')
  }

  /** The ledger sentences of every hand-off not heard yet (in flight, queued, or timed out and not
   *  un-marked already): a paused reply puts them back to unsaid. */
  unheardSentences(): string[] {
    return this.records.flatMap(record =>
      record.state === 'handed' || (record.state === 'unheard' && !record.unmarked) ? record.sentences : []
    )
  }

  /** The waiting hand-offs were heard after all (their reading started late). */
  heardLate(): HandOff[] {
    const late = this.waiting()
    late.forEach(record => (record.state = 'heard'))

    return late
  }

  /** The reply's sentences, in order, but those a heard hand-off carried. */
  notHeard(sentences: readonly string[]): string[] {
    const heard = new Map<string, number>()

    for (const record of this.records) {
      if (record.state === 'heard') {
        record.sentences.forEach(sentence => heard.set(sentence, (heard.get(sentence) ?? 0) + 1))
      }
    }

    return sentences.filter(sentence => {
      const count = heard.get(sentence) ?? 0
      heard.set(sentence, count - 1)

      return count <= 0
    })
  }

  /** A settled reply's retry is waiting for the floor. */
  get retrying(): boolean {
    return this.retryTimer !== null
  }

  /** Run `poll` every `ms` until `stopRetry` (the settled reply's retry, once the floor is free). */
  retryEvery(poll: () => void, ms: number): void {
    this.stopRetry()
    this.retryTimer = window.setInterval(poll, ms)
  }

  stopRetry(): void {
    if (this.retryTimer !== null) {
      window.clearInterval(this.retryTimer)
      this.retryTimer = null
    }
  }

  /** A paused reply: its unheard hand-offs go (their sentences are unsaid again) and nothing is
   *  retried; the heard ones stay, so what was heard is never "not heard yet". */
  dropUnheard(): void {
    this.records = this.records.filter(record => record.state === 'heard')
    this.stopRetry()
  }

  /** A newer request or a new call: no reply state of the one before is kept. */
  clear(): void {
    this.records = []
    this.stopRetry()
    this.paused = false
    this.stopSettled = false
    this.userSpoke = false
  }
}
