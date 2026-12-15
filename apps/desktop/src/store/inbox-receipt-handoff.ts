/**
 * The Inbox read receipt of a result that opens in ANOTHER window (a pop-out, because another owner's
 * same-id chat holds it here). The window that took the click knows the `read_revision` the person
 * opened; the receiving window must write its receipt at that revision, or a mark-unread made while
 * it loads or waits for focus would be cleared by a receipt read later. The offer rides the renderer
 * relay (Electron IPC between this app's own windows), never the pop-out's URL: a URL is not read
 * authority. A new window asks for the offers of its own owner and session once it boots; a window
 * already open for it (reused, not reloaded) takes the broadcast. An offer only ever names a revision
 * the backend compares (`inbox.read` refuses a stale one): it can keep a result unread, never clear a
 * newer mark-unread.
 */
import { randomUuid } from '@hermes/shared'

import { normalizeProfileKey } from './profile'

export interface InboxReceiptOffer {
  at: number
  connectionId: null | string
  id: string
  profile: string
  seen: number
  sessionId: string
}

const OFFER = 'inbox-receipt-offer'
const ASK = 'inbox-receipt-ask'
// As long as a receipt waits for its transcript (`session-display` DISPLAY_WAIT_MS).
export const OFFER_TTL_MS = 60_000

const offers = new Map<string, InboxReceiptOffer>()

export const offerKey = (connectionId: null | string | undefined, profile: string, sessionId: string) =>
  `${(connectionId ?? '').trim() || 'local'}\u0000${normalizeProfileKey(profile)}\u0000${sessionId}`

function relay() {
  return typeof window === 'undefined' ? undefined : window.hermesDesktop?.windowRelay
}

function fresh(offer: InboxReceiptOffer): boolean {
  return Date.now() - offer.at < OFFER_TTL_MS
}

function isOffer(value: unknown): value is InboxReceiptOffer {
  const offer = value as InboxReceiptOffer | null

  return Boolean(
    offer &&
      typeof offer.id === 'string' &&
      typeof offer.sessionId === 'string' &&
      typeof offer.profile === 'string' &&
      (offer.connectionId === null || typeof offer.connectionId === 'string') &&
      Number.isInteger(offer.seen) &&
      offer.seen >= 0 &&
      typeof offer.at === 'number'
  )
}

/** The clicking window: hand the revision the person opened to the window that will show the result. */
export function offerInboxReceipt(
  owner: { connectionId: null | string; profile: string },
  sessionId: string,
  seen: number
): void {
  const offer: InboxReceiptOffer = {
    at: Date.now(),
    connectionId: owner.connectionId,
    id: randomUuid(),
    profile: owner.profile,
    seen,
    sessionId
  }

  offers.set(offerKey(owner.connectionId, owner.profile, sessionId), offer)
  relay()?.send({ offer, type: OFFER })
}

/** The clicking window answers a booting window's ask with the live offer for its owner and session,
 *  once: the offer is consumed. Returns the unsubscribe. */
export function answerInboxReceiptAsks(): () => void {
  const bus = relay()

  return (
    bus?.onMessage(payload => {
      const ask = payload as { key?: unknown; type?: unknown } | null

      if (ask?.type !== ASK || typeof ask.key !== 'string') {
        return
      }

      const offer = offers.get(ask.key)
      offers.delete(ask.key)

      if (offer && fresh(offer)) {
        bus.send({ offer, type: OFFER })
      }
    }) ?? (() => {})
  )
}

/** The receiving window: take offers for `key()` (its own owner and session) from the broadcast, and ask
 *  for one made before it booted. Each offer is taken once. Returns the unsubscribe. */
export function takeInboxReceiptOffers(
  key: () => null | string,
  take: (offer: InboxReceiptOffer) => void
): () => void {
  const bus = relay()
  const taken = new Set<string>()

  const stop =
    bus?.onMessage(payload => {
      const message = payload as { offer?: unknown; type?: unknown } | null

      if (message?.type !== OFFER || !isOffer(message.offer) || !fresh(message.offer) || taken.has(message.offer.id)) {
        return
      }

      const { connectionId, profile, sessionId } = message.offer

      if (offerKey(connectionId, profile, sessionId) !== key()) {
        return
      }

      taken.add(message.offer.id)
      take(message.offer)
    }) ?? (() => {})

  const own = key()

  if (own) {
    bus?.send({ key: own, type: ASK })
  }

  return stop
}

/** @internal Tests. */
export function _resetInboxReceiptOffersForTests(): void {
  offers.clear()
}
