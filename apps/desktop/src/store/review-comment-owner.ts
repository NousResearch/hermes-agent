import { computed } from 'nanostores'

import { $repoStatusByCwd, refreshRepoStatus, repoStatusForCwd } from './coding-status'
import {
  $reviewDiff,
  $reviewScope,
  $reviewScopeCwd,
  $reviewScopeTarget,
  $reviewSelectedPath,
  readReviewDiff,
  reviewRepoCwd
} from './review'
import {
  bindReviewCommentsOwner,
  reconcileReviewComments,
  type ReviewCommentOwner,
  type ReviewCommentReader
} from './review-comments'
import { $currentCwd, $selectedStoredSessionId } from './session'

// Joins the review pane (review.ts) to its line comments (review-comments.ts): which review the
// notes on screen belong to, and the re-check of their anchors against what the pane shows.

// The branch last seen in each checkout. A failed or cleared status probe says nothing about the
// checkout, so it keeps this one; '' means no status has come in yet.
const lastBranch = new Map<string, string>()

function checkoutBranch(cwd: string): string {
  const status = repoStatusForCwd(cwd).get()

  if (status) {
    lastBranch.set(cwd, status.branch ?? 'HEAD')
  }

  return lastBranch.get(cwd) ?? ''
}

/** The review on screen. 'main' is whichever chat is in the main slot, so the chat id tells two
 *  main chats in one checkout apart. */
function reviewCommentOwner(): ReviewCommentOwner {
  const target = $reviewScopeTarget.get()
  const cwd = reviewRepoCwd() ?? ''

  return {
    target,
    chatId: (target.startsWith('tile:') ? target.slice('tile:'.length) : $selectedStoredSessionId.get()) ?? '',
    cwd,
    branch: checkoutBranch(cwd),
    scope: $reviewScope.get()
  }
}

export function reviewCommentReader(): ReviewCommentReader {
  return {
    owner: reviewCommentOwner,
    read: readReviewDiff,
    refreshBranch: () => refreshRepoStatus(reviewRepoCwd()),
    target: $reviewScopeTarget.get()
  }
}

// Every diff the pane shows for the selected file re-checks the notes on it.
$reviewDiff.subscribe(diff => {
  const path = $reviewSelectedPath.get()

  if (path && diff !== null) {
    reconcileReviewComments(path, diff)
  }
})

// Notes and the open draft follow the review they were written in.
computed(
  [$reviewScopeTarget, $selectedStoredSessionId, $reviewScope, $reviewScopeCwd, $currentCwd, $repoStatusByCwd],
  reviewCommentOwner
).subscribe(bindReviewCommentsOwner)
