import { $dismissedMainDraftKey } from '@/app/chat/sidebar/provisional-chats'
import { nextFreshDraftKey, retireFreshDraft } from '@/store/fresh-draft-owners'

const dismissed = (key: string): boolean => key === $dismissedMainDraftKey.get()

/** The chat controller's key step for a new-chat request: resume `resumeOwner`'s parked draft
 *  unless the user dismissed it, else open a new one for that owner. */
export const serveFreshDraftKey = (resumeOwner?: string): string => nextFreshDraftKey(resumeOwner, dismissed)

/** The sidebar keeps only the LAST dismissed draft key; retire each one as it is dismissed, so
 *  dismissing B never makes an earlier dismissed A parkable or resumable again. */
export const retireDismissedFreshDrafts = (): (() => void) =>
  $dismissedMainDraftKey.subscribe(key => {
    if (key) {
      retireFreshDraft(key)
    }
  })
