import { useStore } from '@nanostores/react'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { offerSchedule, VISIBLE_OFFER_LIMIT, visibleOffers } from '@/lib/suggestion-offers'
import { $freshDraftKey } from '@/store/composer'
import { $focusedAgentOwner } from '@/store/focused-agent'
import {
  $offerTombstones,
  $suggestionOffers,
  acceptSuggestionOffer,
  dismissSuggestionOffer,
  offerOwnerKey,
  refreshSuggestionOffers
} from '@/store/suggestion-offers'
import type { CronSuggestion, CronSuggestionReview } from '@/types/cron'

import { type ComposerTarget, requestComposerFocus, requestComposerInsert } from '../chat/composer/focus'
import { describeSchedule } from '../routines/routine-schedule'
import { useRoutinesCopy } from '../routines/routines-copy'

type OffersCopy = ReturnType<typeof useI18n>['t']['suggestionOffers']

/** Job-spec keys the review shows in their own rows; every other key is listed under "Other settings". */
const REVIEWED_APART = new Set(['deliver', 'origin', 'prompt', 'schedule'])

/** Where a job's results go, from the backend's resolution: each chat with its exact recipient. */
function deliveryText(review: CronSuggestionReview, copy: OffersCopy, labels: Record<string, string>): string {
  const { deliver, targets } = review

  if (targets === null) {
    return copy.deliveryUnresolved(deliver)
  }

  if (!targets.length) {
    return deliver === 'local' ? copy.deliveryLocal : copy.deliveryNowhere(deliver)
  }

  return targets
    .map(({ chat_id: chat, platform, thread_id: thread }) => {
      const place = labels[platform] ?? platform

      return chat ? copy.deliveryTo(place, thread ? `${chat} / ${thread}` : chat) : place
    })
    .join(' · ')
}

interface SuggestionOffersProps {
  /** The composer an opened step's draft lands in, unsent. */
  target: ComposerTarget
}

/**
 * The empty chat's suggestions for the agent it belongs to: at most three pending offers from its
 * suggestion store, the rest behind "Show all". A step's Open draft puts its draft in the message
 * box, unsent (clearing it cancels; nothing runs); an automation's Schedule creates the job.
 * Dismiss hides it in this agent only. Shows nothing until the agent's list is known, and nothing
 * when it cannot be read.
 */
export function SuggestionOffers({ target }: SuggestionOffersProps) {
  const { locale, t } = useI18n()
  const copy = t.suggestionOffers
  const routines = useRoutinesCopy()
  const words = { copy: routines, dayName: (day: string) => t.cron.days[day] ?? day, locale }
  const owner = useStore($focusedAgentOwner)
  const state = useStore($suggestionOffers)
  const hidden = useStore($offerTombstones)
  const [all, setAll] = useState(false)
  const [busy, setBusy] = useState<null | string>(null)
  const [notice, setNotice] = useState('')
  const [reviewing, setReviewing] = useState<null | string>(null)
  const connectionId = owner?.connectionId
  const profile = owner?.profile
  const draftKey = useStore($freshDraftKey)
  const view = useRef<AbortSignal | null>(null)

  useLayoutEffect(() => {
    setBusy(null)
    setNotice('')
    setAll(false)
    setReviewing(null)

    const lifetime = new AbortController()
    view.current = lifetime.signal

    return () => lifetime.abort()
  }, [connectionId, profile, target, draftKey])

  useEffect(() => {
    if (profile === undefined) {
      return
    }

    // Offers arrive in the background (an installed blueprint, a review): read again when the
    // window comes back, not only when the agent changes.
    const refresh = () => void refreshSuggestionOffers({ connectionId, profile })

    refresh()
    window.addEventListener('focus', refresh)

    return () => window.removeEventListener('focus', refresh)
  }, [connectionId, profile])

  if (!owner || state.owner !== offerOwnerKey(owner) || state.status !== 'ready') {
    return null
  }

  const { shown, total } = visibleOffers(state.items, hidden, state.owner, all ? Infinity : VISIBLE_OFFER_LIMIT)

  if (!total && !notice) {
    return null
  }

  const accept = async (offer: CronSuggestion, specDigest?: string) => {
    const started = view.current
    const current = () => {
      const focused = $focusedAgentOwner.get()
      return (
        started &&
        !started.aborted &&
        draftKey === $freshDraftKey.get() &&
        focused &&
        offerOwnerKey(focused) === state.owner
      )
    }
    setBusy(offer.id)

    try {
      const result = await acceptSuggestionOffer(owner, offer.id, undefined, specDigest)

      if (!current()) {
        return
      }

      if (result?.kind === 'step') {
        // Delivered now, while current() still holds: a deferred insert would land in whichever
        // composer subscribes to the target by the time the timer fires (another chat's).
        requestComposerInsert(result.draft, { immediate: true, target })
        requestComposerFocus(target)
        setNotice(copy.draftReady)
      } else if (result?.kind === 'job') {
        setReviewing(null)
        setNotice(copy.scheduled(offer.title))
      }
    } catch {
      if (current()) {
        if (specDigest) {
          // Refused (often because the suggestion changed): show its current spec for a new review.
          void refreshSuggestionOffers(owner)
        }

        setNotice(specDigest ? copy.scheduleFailed : copy.acceptFailed)
      }
    } finally {
      if (started && !started.aborted) {
        setBusy(null)
      }
    }
  }

  const dismiss = async (offer: CronSuggestion) => {
    const started = view.current
    const dismissed = await dismissSuggestionOffer(owner, offer.id)
    if (started && !started.aborted) {
      setNotice(dismissed ? '' : copy.dismissFailed)
    }
  }

  return (
    <section aria-label={copy.title} className="discovery-suggestion-offers" data-slot="suggestion-offers">
      {total > 0 && (
        <>
          <p className="discovery-welcome-eyebrow">{copy.title}</p>
          <ul aria-label={copy.title} className="discovery-welcome-card discovery-check-in-rows">
            {shown.map(offer => {
              const step = offer.kind === 'step'
              // The review stays open only while the listed spec is the one it opened on: a refresh
              // bringing a changed spec closes it, so Schedule never confirms unread effects.
              const reviewKey = `${offer.id}\u0000${offer.review?.spec_digest ?? ''}`
              const open = !step && reviewing === reviewKey
              const review = open ? offer.review : undefined
              const others = Object.entries(offer.job_spec ?? {}).filter(([key]) => !REVIEWED_APART.has(key))

              return (
                <li data-kind={step ? 'step' : 'job'} data-offer-id={offer.id} key={offer.id}>
                  <div className="discovery-suggestion-row">
                    <Codicon aria-hidden className="discovery-welcome-glyph" name={step ? 'edit' : 'zap'} />
                    <span className="discovery-welcome-place-text">
                      <span className="discovery-welcome-place-name">{offer.title}</span>
                      <span className="discovery-welcome-place-line">
                        {step
                          ? copy.stepLine
                          : copy.jobLine(describeSchedule(offerSchedule(offer.job_spec?.schedule), words))}
                      </span>
                      {offer.goal?.title && (
                        <span className="discovery-welcome-place-line">{copy.forGoal(offer.goal.title)}</span>
                      )}
                    </span>
                    <span className="discovery-suggestion-actions">
                      <Button
                        disabled={busy === offer.id}
                        onClick={() => (step ? void accept(offer) : setReviewing(open ? null : reviewKey))}
                        size="sm"
                      >
                        {step ? copy.openDraft : copy.schedule}
                      </Button>
                      <Button onClick={() => void dismiss(offer)} size="sm" variant="secondary">
                        {copy.dismiss}
                      </Button>
                    </span>
                  </div>
                  {open && (
                    <div aria-label={copy.reviewTitle} className="discovery-suggestion-review" role="group">
                      <p className="discovery-welcome-place-name">{copy.reviewTitle}</p>
                      <dl>
                        <dt>{copy.instructionsLabel}</dt>
                        <dd className="discovery-suggestion-instructions">
                          {String(offer.job_spec?.prompt ?? '').trim() || copy.noInstructions}
                        </dd>
                        <dt>{copy.whenLabel}</dt>
                        <dd>{describeSchedule(offerSchedule(offer.job_spec?.schedule), words)}</dd>
                        <dt>{copy.deliveryLabel}</dt>
                        <dd>{review ? deliveryText(review, copy, t.cron.deliveryLabels) : copy.deliveryUnknown}</dd>
                        {others.length > 0 && (
                          <>
                            <dt>{copy.otherLabel}</dt>
                            {others.map(([key, value]) => (
                              <dd key={key}>{`${key}: ${typeof value === 'string' ? value : JSON.stringify(value)}`}</dd>
                            ))}
                          </>
                        )}
                      </dl>
                      <span className="discovery-suggestion-actions">
                        <Button
                          disabled={!review || busy === offer.id}
                          onClick={() => void accept(offer, review?.spec_digest)}
                          size="sm"
                        >
                          {copy.confirmSchedule}
                        </Button>
                        <Button onClick={() => setReviewing(null)} size="sm" variant="secondary">
                          {copy.cancelReview}
                        </Button>
                      </span>
                    </div>
                  )}
                </li>
              )
            })}
          </ul>
          {total > VISIBLE_OFFER_LIMIT && (
            <Button className="discovery-ideas-toggle" onClick={() => setAll(!all)} size="inline" variant="text">
              {all ? copy.showFewer : copy.showAll(total)}
            </Button>
          )}
        </>
      )}
      {notice && (
        <p className="discovery-landing-subtitle" role="status">
          {notice}
        </p>
      )}
    </section>
  )
}
