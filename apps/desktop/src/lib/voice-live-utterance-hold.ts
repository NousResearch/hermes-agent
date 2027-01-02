import type { LiveTranscriptFragment, VoiceLiveDelegationOptions } from '@/lib/voice-live'
import { promisesWork } from '@/lib/voice-live-promise'
import { isVoiceRequestWords } from '@/lib/voice-stop-word'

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
/** GPT-Live opens its delegation within ~1-5 s of its hand-off line (live takes). A line that
 *  promised work and is followed by this much quiet with no delegation was never handed off. */
export const PROMISE_RECOVERY_MS = 3_000
/** A hand-off GPT-Live opens this soon after a recovery, while that is still the task and the user
 *  has said nothing new since ("Thanks." is not new), is the request the recovery already submitted. */
const RECOVERY_JOIN_MS = 5_000
/** The id a recovered hand-off runs under: the vendor never opened it, so it never goes on the wire. */
const RECOVERED_DELEGATION_PREFIX = 'recovered_'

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
  asideExpired(): void
  /** A hand-off GPT-Live promised and never opened now runs as `id` (see `heardVoice`). */
  delegationRecovered(id: string): void
  /** The session closed: nothing more is handed to the hook. */
  finalized(): boolean
  contextWindow(): LiveTranscriptFragment[]
  onDelegation(
    delegationId: string,
    context: LiveTranscriptFragment[],
    options: VoiceLiveDelegationOptions
  ): Promise<void> | void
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
  private readonly asideTimers = new Set<number>()
  private lastUserAt = 0
  /** The newest utterance that settled with no delegation and no task to be an aside to, and what
   *  the voice has said since the user last spoke: a promise there, with no delegation after it,
   *  is handed to Hermes as GPT-Live's own delegation would have been. */
  private unclaimed: null | number = null
  private replySinceUser = ''
  private recoveryTimer: null | number = null
  private recovered = 0
  /** The last recovery, when it fired and what the user said since: vendor hand-offs inside
   *  RECOVERY_JOIN_MS join it until the user says something new. */
  private recoveredJoin: null | { at: number; id: string; said: string } = null
  /** A recovered hand-off GPT-Live opened late → its vendor id. */
  private readonly recoveredWire = new Map<string, string>()
  /** A delegation held while the user may still be talking: the newest id, the user utterance it
   *  is for (the voice's words inside it are not part of the request), when, and its timer. */
  private heldDelegation: null | {
    id: string
    handoffText?: string
    since: number
    timer: number
    utterance: number
  } = null

  constructor(host: UtteranceHoldHost) {
    this.host = host
  }

  /** A pause in voice output is not permission to resume a reading until the hook has had
   *  the chance to discard it. A new utterance can start while an earlier decision is pending. */
  get pending(): boolean {
    return this.utteranceTimer !== null || this.asideTimers.size > 0
  }

  /** A status question can settle before a correction. Only replacing the reading retires
   *  all its decisions, so their deadlines cannot discard the next reading. */
  releaseAsides(): void {
    for (const timer of this.asideTimers) {
      window.clearTimeout(timer)
    }
    this.asideTimers.clear()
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

    // A late fragment of the same request keeps the voice's reply to it; a new utterance ends it.
    if (!this.utterance && this.utteranceTimer === null) {
      this.unclaimed = null
      this.replySinceUser = ''
    }

    this.clearRecovery()
    this.utterance += text

    if (this.recoveredJoin) {
      this.recoveredJoin.said += text
    }

    if (this.utteranceTimer !== null) {
      window.clearTimeout(this.utteranceTimer)
    }

    this.utteranceTimer = window.setTimeout(async () => {
      if (this.heldDelegation) {
        return
      }

      const utterance = this.utteranceId
      const request = this.closeUtterance() ?? ''
      const active = this.host.activeDelegationId()

      if (request && active && !this.host.finalized()) {
        // Discard the uncertain reading, but later chunks still wait for any newer decision.
        const timer = window.setTimeout(() => {
          this.asideTimers.delete(timer)
          this.host.asideExpired()
        }, DELEGATION_HOLD_MAX_MS)
        this.asideTimers.add(timer)

        try {
          await this.host.onDelegation(active, this.host.contextWindow(), { action: 'aside', request, utterance })
        } finally {
          if (this.asideTimers.delete(timer)) {
            window.clearTimeout(timer)
          }
        }
      } else if (request) {
        this.unclaimed = utterance
        this.armRecovery()
      }
    }, ASIDE_SETTLE_MS)
  }

  /** The voice's own words (never text it was handed to read). */
  heardVoice(text: string): void {
    this.replySinceUser += text
    this.armRecovery()
  }

  /** One check, PROMISE_RECOVERY_MS after the voice's last word: the user's settled request had no
   *  delegation, and the voice's reply to it was a promise to do the work. Once per utterance. */
  private armRecovery(): void {
    this.clearRecovery()

    if (this.unclaimed === null || !this.replySinceUser.trim()) {
      return
    }

    this.recoveryTimer = window.setTimeout(() => {
      this.recoveryTimer = null
      const utterance = this.unclaimed

      if (utterance === null || this.host.activeDelegationId() || !promisesWork(this.replySinceUser)) {
        return
      }

      this.unclaimed = null
      this.recovered += 1
      const id = `${RECOVERED_DELEGATION_PREFIX}${this.recovered}`
      this.recoveredJoin = { at: Date.now(), id, said: '' }

      if (!this.host.finalized()) {
        this.host.delegationRecovered(id)
        void this.host.onDelegation(id, requestContext(this.host.contextWindow(), utterance), { utterance })
      }
    }, PROMISE_RECOVERY_MS)
  }

  private clearRecovery(): void {
    if (this.recoveryTimer !== null) {
      window.clearTimeout(this.recoveryTimer)
      this.recoveryTimer = null
    }
  }

  /** GPT-Live opened, late, the hand-off a recovery already submitted (within RECOVERY_JOIN_MS,
   *  while it is still the task and the user said nothing new): the running turn answers it, and its
   *  result now goes out under `id`. A second late one in the window joins too. */
  joinsRecovery(id: string): boolean {
    const recovered = this.recoveredJoin

    if (
      !recovered ||
      Date.now() - recovered.at > RECOVERY_JOIN_MS ||
      this.host.activeDelegationId() !== recovered.id ||
      isVoiceRequestWords(recovered.said)
    ) {
      return false
    }

    this.recoveredWire.set(recovered.id, id)

    return true
  }

  /** The `delegation_id` an append for `delegationId` carries: a recovered hand-off GPT-Live never
   *  opened is the session's own (null), as the greeting is. */
  wireId(delegationId: null | string): null | string {
    if (!delegationId?.startsWith(RECOVERED_DELEGATION_PREFIX)) {
      return delegationId
    }

    return this.recoveredWire.get(delegationId) ?? null
  }

  /** Hand a delegation to the hook now, or hold it while the user may still be finishing their
   *  request (a second one GPT-Live opens for the rest of it replaces the first). */
  delegationCreated(id: string, handoffText?: string): void {
    this.releaseAsides()
    const now = Date.now()
    this.unclaimed = null
    this.clearRecovery()
    const held = this.heldDelegation

    if (held) {
      held.id = id
      held.handoffText = handoffText
    } else if (now - this.lastUserAt < DELEGATION_SETTLE_MS) {
      this.heldDelegation = { id, handoffText, since: now, timer: 0, utterance: this.utteranceId }
    } else {
      this.openDelegation(id, this.host.contextWindow(), handoffText)

      return
    }

    this.armDelegationHold()
  }

  /** The session closed: drop the open utterance's settle and any held delegation. */
  dispose(): void {
    this.releaseAsides()
    this.clearRecovery()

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
        this.openDelegation(held.id, requestContext(this.host.contextWindow(), held.utterance), held.handoffText)
      },
      Math.max(0, wait)
    )
  }

  /** The delegation owns what the user just said: words after it are a new utterance. */
  private openDelegation(id: string, context: LiveTranscriptFragment[], handoffText?: string): void {
    if (this.host.finalized()) {
      return
    }

    const utterance = this.utteranceId
    this.closeUtterance()
    void this.host.onDelegation(id, context, { utterance, handoffText })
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
