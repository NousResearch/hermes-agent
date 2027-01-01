import { adoptDraftToolPanel } from '@/app/redesign/chat-tool-panel'
import { announceNewSessionDraftKey } from '@/store/composer'
import { adoptDraftPreviewTabs } from '@/store/preview'
import type { AgentProfileRoute } from '@/store/profile'
import { adoptDraftReviewComments } from '@/store/review-comments'

/** A new chat takes over what its pre-session draft gathered, once the create returns its stored id. */
export function adoptNewSessionDraft(stored: string, owner: AgentProfileRoute | null): void {
  // Anything still parked under the pre-session draft bucket belongs to this chat now (#114122); the
  // composer moves it on scope swap.
  announceNewSessionDraftKey(stored)
  // The draft's preview tabs follow it the same way (#73890).
  adoptDraftPreviewTabs(stored, owner)
  // ...and so does the tool panel it opened (redesign).
  adoptDraftToolPanel(stored)
  // ...and so do the review pane's held notes and open comment.
  adoptDraftReviewComments(stored)
}
