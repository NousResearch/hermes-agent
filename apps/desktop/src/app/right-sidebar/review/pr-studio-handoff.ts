import { pluginRest } from '@/api/plugins'
import { requestComposerSubmit } from '@/app/chat/composer/focus'
import type { HermesReviewScope } from '@/global'
import type { Translations } from '@/i18n/types'
import { repoStatusForCwd } from '@/store/coding-status'
import { notify, notifyError } from '@/store/notifications'
import { $reviewShipInfo, reviewCommentReader } from '@/store/review'
import { $reviewComments, prepareReviewCommentHandoff, removeSentReviewComments } from '@/store/review-comments'
import {
  notesAlreadyInPrStudio,
  planPrStudioHandoff,
  PR_STUDIO_PLUGIN,
  prStudioGate,
  prStudioHandoffPrompt,
  type PrStudioReview,
  prStudioTarget
} from '@/store/review-pr-studio'

type CodingCopy = Translations['statusStack']['coding']

const CONFIRM_POLL_MS = 2000
const CONFIRM_TRIES = 45

let busy = false

async function storedReview(repo: string, number: number): Promise<null | PrStudioReview> {
  const query = new URLSearchParams({ number: String(number), repo })
  const res = await pluginRest<{ review: null | PrStudioReview }>(PR_STUDIO_PLUGIN, `/findings?${query}`)

  return res.review ?? null
}

/** Hand the checked notes to PR Studio as draft comments on the branch's
 *  pull request (see review-pr-studio.ts). Notes leave this pane only once
 *  PR Studio's stored review shows their exact text; until then they stay,
 *  and a second click first drops the ones PR Studio already holds. */
export async function handOffReviewNotesToPrStudio(c: CodingCopy): Promise<void> {
  if (busy) {
    return
  }

  busy = true

  try {
    const reader = reviewCommentReader()
    const owner = reader.owner()
    const target = prStudioTarget($reviewShipInfo.get().pr)

    const refusal = prStudioGate(owner.scope as HermesReviewScope, repoStatusForCwd(owner.cwd).get(), target)

    if (refusal || !target) {
      notifyError(new Error(c.prStudioRefusal[refusal ?? 'noPullRequest']), c.prStudioHandoff)

      return
    }

    const handoff = await prepareReviewCommentHandoff(reader)

    if (!handoff) {
      return
    }

    if ('unreadable' in handoff) {
      notifyError(new Error(c.commentsNotRechecked(handoff.unreadable.join(', '))), c.prStudioHandoff)

      return
    }

    const ids = new Set(handoff.ids)
    const notes = $reviewComments.get().filter(note => ids.has(note.id))
    let stored: null | PrStudioReview

    try {
      stored = await storedReview(target.repo, target.number)
    } catch {
      notifyError(new Error(c.prStudioUnavailable), c.prStudioHandoff)

      return
    }

    const plan = planPrStudioHandoff(notes, stored, target)

    if (typeof plan === 'string') {
      notifyError(new Error(c.prStudioRefusal[plan]), c.prStudioHandoff)

      return
    }

    if (plan.already.length > 0) {
      removeSentReviewComments(plan.already)
      notify({ kind: 'info', message: c.prStudioAlready(plan.already.length) })
    }

    if (plan.send.length === 0) {
      return
    }

    if (!requestComposerSubmit(prStudioHandoffPrompt(plan.args), { target: handoff.target })) {
      notifyError(new Error(c.agentShipUnavailable), c.prStudioHandoff)

      return
    }

    const sent = new Set(plan.send)
    const pending = notes.filter(note => sent.has(note.id))

    for (let attempt = 0; attempt < CONFIRM_TRIES; attempt += 1) {
      await new Promise(resolve => setTimeout(resolve, CONFIRM_POLL_MS))
      const review = await storedReview(target.repo, target.number).catch(() => null)
      const delivered = notesAlreadyInPrStudio(pending, review)

      if (delivered.length === pending.length) {
        removeSentReviewComments(delivered)
        notify({ kind: 'success', message: c.prStudioDelivered(delivered.length) })

        return
      }
    }

    notify({ kind: 'warning', message: c.prStudioUnconfirmed })
  } finally {
    busy = false
  }
}
