import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { Button } from '@/components/ui/button'
import {
  $specialistOfferDue,
  declineSpecialistOffer,
  firstBrief,
  noteSpecialistOfferShown,
  takeSpecialistOffer
} from '@/store/specialist-offer'

import { type ComposerTarget, requestComposerFocus, requestComposerInsert } from '../chat/composer/focus'

import { useSpecialistOfferCopy } from './specialist-offer-copy'

interface SpecialistOfferProps {
  /** The composer the draft lands in. */
  target: ComposerTarget
}

/**
 * Under a newcomer's "Welcome back." after their first result: an optional specialist on that same
 * brief. Taking it drafts the request in the composer, the person's first brief carried in, for them
 * to read and send; nothing is sent for them. No thanks retires it.
 */
export function SpecialistOffer({ target }: SpecialistOfferProps) {
  const due = useStore($specialistOfferDue)
  const copy = useSpecialistOfferCopy()

  useEffect(() => {
    if (due) {
      noteSpecialistOfferShown()
    }
  }, [due])

  if (!due) {
    return null
  }

  const take = async () => {
    takeSpecialistOffer()
    const brief = await firstBrief()

    requestComposerInsert(brief ? copy.draft(brief) : copy.draftWithoutBrief, { target })
    requestComposerFocus(target)
  }

  return (
    <section aria-label={copy.title} className="discovery-specialist-offer" data-slot="specialist-offer">
      <p className="discovery-specialist-offer-title">{copy.title}</p>
      <p className="discovery-landing-subtitle">{copy.line}</p>
      <div className="discovery-check-in-answers">
        <Button className="discovery-landing-action" onClick={() => void take()}>
          {copy.take}
        </Button>
        <Button className="discovery-landing-action" onClick={declineSpecialistOffer} variant="secondary">
          {copy.decline}
        </Button>
      </div>
    </section>
  )
}
