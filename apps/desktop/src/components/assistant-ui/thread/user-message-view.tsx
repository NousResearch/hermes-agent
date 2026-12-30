import { useMemo, useState } from 'react'

import { ErrorBoundary } from '@/components/error-boundary'
import { type Contribution, useContributions } from '@/contrib'
import { USER_MESSAGE_AREA, type UserMessageContribution, type UserMessageView } from '@/lib/user-message-view'

/** First registration that claims the message. A contribution that throws is skipped. */
function firstClaim(contributions: readonly Contribution[], text: string) {
  for (const contribution of contributions) {
    try {
      const view = (contribution.data as UserMessageContribution).resolve({ text })

      if (view?.text.trim()) {
        return { contribution, view }
      }
    } catch (error) {
      console.warn(`[${USER_MESSAGE_AREA}] ${contribution.id} failed to resolve`, error)
    }
  }

  return null
}

/** What a user message shows. A claim whose `below` throws is dropped, so the
 *  words it took out of the bubble come back. */
export function useUserMessageView(text: string): UserMessageView {
  const contributions = useContributions(USER_MESSAGE_AREA)
  const claim = useMemo(() => firstClaim(contributions, text), [contributions, text])
  const [failed, setFailed] = useState<Contribution>()

  if (!claim || claim.contribution === failed) {
    return { below: null, text }
  }

  const { contribution, view } = claim

  return {
    below: (
      <ErrorBoundary fallback={() => null} label={`contrib:${contribution.id}`} onError={() => setFailed(contribution)}>
        <div className="mb-2" data-slot="aui_user-message-below">
          {view.below}
        </div>
      </ErrorBoundary>
    ),
    text: view.text
  }
}
