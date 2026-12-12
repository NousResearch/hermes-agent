import type { LiveTranscriptFragment, VoiceLiveDelegationOptions } from '@/lib/voice-live'

/** Quiet after the user's last transcript fragment before their utterance counts as finished:
 *  GPT-Live opens a delegation for it within ~0.5 s when it hands it off at all. */
const ASIDE_SETTLE_MS = 1_500
/** GPT-Live opens a delegation at a short pause mid-request (live: 0.6-0.7 s before "and save it to
 *  a file…", which became a separate request). A delegation that arrives while the user may still be
 *  talking is held until no words of theirs have arrived for this long (the words after a pause
 *  arrive ~0.5 s after they are said), and what they add joins its request; the hold, not the aside
 *  settle, closes that utterance. The voice's own spoken acknowledgement is not held. */
const DELEGATION_SETTLE_MS = 1_500
const DELEGATION_HOLD_MAX_MS = 8_000

/** The request is the user's words, all of them, from where their utterance began: what the voice
 *  said inside it (an acknowledgement in a pause, before or after the delegation) is not. */
function requestContext(fragments: LiveTranscriptFragment[], utterance: number): LiveTranscriptFragment[] {
  const start = fragments.findIndex(fragment => fragment.speaker === 'user' && fragment.utterance === utterance)

  if (start < 0) {
    return fragments
  }

  return [...fragments.slice(0, start), ...fragments.slice(start).filter(fragment => fragment.speaker === 'user')]
}

/** What the hold reads from (and hands delegations to) the GPT-Live session that owns it. */
export interface UtteranceHoldHost {
  /** The delegation Hermes is answering now; an aside goes to it. */
  activeDelegationId(): null | string
  /** The session closed: nothing more is handed to the hook. */
  finalized(): boolean
  contextWindow(): LiveTranscriptFragment[]
  onDelegation(delegationId: string, context: LiveTranscriptFragment[], options: VoiceLiveDelegationOptions): void
}

/** GPT-Live utterance tracking and the delegation hold: which utterance each user fragment belongs
 *  to, when it settles (an `aside` when no delegation claimed it), and holding a delegation opened
 *  while the user may still be talking. Owns every timer these rules need. */
export class LiveUtteranceHold {
  private readonly host: UtteranceHoldHost
  /** The user's open utterance so far (closed by the delegation GPT-Live opens for it, or by its
   *  settle), and its number. */
  private utterance = ''
  private utteranceId = 0
  private utteranceTimer: null | number = null
  private lastUserAt = 0
  /** A delegation held while the user may still be talking: the newest id, the user utterance it
   *  is for (the voice's words inside it are not part of the request), when, and its timer. */
  private heldDelegation: null | {
    id: string
    since: number
    timer: number
    utterance: number
  } = null

  constructor(host: UtteranceHoldHost) {
    this.host = host
  }

  /** The number of the utterance a user fragment belongs to: the open one, else a new one. */
  openUtterance(): number {
    if (!this.utterance && this.utteranceTimer === null) {
      this.utteranceId += 1
    }

    return this.utteranceId
  }

  /** GPT-Live treats a correction to the task it delegated ("actually, swap Paris for Rome") as
   *  the client's to apply: it often says "okay, checking Rome" and opens no new delegation (the
   *  live-delegation guide: "when the user changes a request, update the active task in your
   *  application"). An utterance that settles with no delegation after a task was delegated in this
   *  call goes to the hook as an `aside`, which decides whether it concerns that task. */
  heardUser(text: string): void {
    this.lastUserAt = Date.now()
    this.utterance += text

    if (this.utteranceTimer !== null) {
      window.clearTimeout(this.utteranceTimer)
    }

    this.utteranceTimer = window.setTimeout(() => {
      if (this.heldDelegation) {
        return
      }

      const utterance = this.utteranceId
      const request = this.closeUtterance() ?? ''
      const active = this.host.activeDelegationId()

      if (request && active && !this.host.finalized()) {
        this.host.onDelegation(active, this.host.contextWindow(), { action: 'aside', request, utterance })
      }
    }, ASIDE_SETTLE_MS)
  }

  /** Hand a delegation to the hook now, or hold it while the user may still be finishing their
   *  request (a second one GPT-Live opens for the rest of it replaces the first). */
  delegationCreated(id: string): void {
    const now = Date.now()
    const held = this.heldDelegation

    if (held) {
      held.id = id
    } else if (now - this.lastUserAt < DELEGATION_SETTLE_MS) {
      this.heldDelegation = { id, since: now, timer: 0, utterance: this.utteranceId }
    } else {
      this.openDelegation(id, this.host.contextWindow())

      return
    }

    this.armDelegationHold()
  }

  /** The session closed: drop the open utterance's settle and any held delegation. */
  dispose(): void {
    if (this.utteranceTimer !== null) {
      window.clearTimeout(this.utteranceTimer)
      this.utteranceTimer = null
    }

    if (this.heldDelegation) {
      window.clearTimeout(this.heldDelegation.timer)
      this.heldDelegation = null
    }
  }

  private armDelegationHold(): void {
    const held = this.heldDelegation

    if (!held) {
      return
    }

    window.clearTimeout(held.timer)
    const now = Date.now()
    const wait = Math.min(DELEGATION_SETTLE_MS - (now - this.lastUserAt), DELEGATION_HOLD_MAX_MS - (now - held.since))

    held.timer = window.setTimeout(
      () => {
        const at = Date.now()

        if (at - this.lastUserAt < DELEGATION_SETTLE_MS && at - held.since < DELEGATION_HOLD_MAX_MS) {
          this.armDelegationHold()

          return
        }

        this.heldDelegation = null
        this.openDelegation(held.id, requestContext(this.host.contextWindow(), held.utterance))
      },
      Math.max(0, wait)
    )
  }

  /** The delegation owns what the user just said: words after it are a new utterance. */
  private openDelegation(id: string, context: LiveTranscriptFragment[]): void {
    if (this.host.finalized()) {
      return
    }

    const utterance = this.utteranceId
    this.closeUtterance()
    this.host.onDelegation(id, context, { utterance })
  }

  /** End the open utterance: a delegation GPT-Live opened for it owns it (a correction said right
   *  after is a new utterance, however soon), or it settled. Returns its text (the settle reads it). */
  private closeUtterance(): string | undefined {
    if (this.utteranceTimer !== null) {
      window.clearTimeout(this.utteranceTimer)
      this.utteranceTimer = null
    }

    const text = this.utterance.replace(/\s+/g, ' ').trim()
    this.utterance = ''

    return text || undefined
  }
}
