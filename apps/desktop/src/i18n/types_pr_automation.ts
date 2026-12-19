/** Review pane copy for the open pull request: the per-chat review watch and
 *  the repository-governed "merge when ready" request. */
export interface PrAutomationTranslations {
  title: (number: number) => string
  // Review watch
  watchReviews: string
  watchReviewsTip: string
  watchBudget: (count: number) => string
  watching: (used: number, budget: number) => string
  stopWatching: string
  resume: string
  suspendedBaseChanged: string
  suspendedBudget: string
  suspendedClosed: string
  suspendedExpired: string
  watchFailed: string
  draftFrom: (author: string) => string
  draftChangesRequested: string
  draftCommented: string
  draftStale: string
  sendDraft: string
  dismissDraft: string
  draftSendUnavailable: string
  repairInstruction: (number: number, url: string) => string
  // Merge when ready
  mergeWhenReady: string
  mergeWhenReadyTip: string
  confirmTitle: string
  confirmBody: string
  repository: string
  targetCommit: string
  method: string
  methodMerge: string
  methodSquash: string
  methodRebase: string
  mergeQueueNote: string
  confirmRequest: string
  requesting: string
  autoMergeOn: (method: string, sha: string) => string
  revoke: string
  revokeFailed: string
  requestFailed: string
  notAllowed: string
  cannotQueue: string
  isDraft: string
}
