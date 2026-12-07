import type { ReviewContextCopy } from './types_review_context'

export const deReviewContext: ReviewContextCopy = {
  scopeUncommitted: 'Nicht committet',
  scopeBranch: 'Branch',
  scopeLastTurn: 'Letzte Runde',
  readOnlyScope: 'Schreibgeschützte Ansicht — Stage, Zurücksetzen und Commit gelten nur für „Nicht committet“',
  turnDiffLabel: 'Runden-Diff · Schreibgeschützt',
  readOnlyTurnDiff: 'Schreibgeschützter Runden-Diff — aus den Änderungen dieser Runde erfasst',
  returnToChatFolder: 'Zum Chat-Ordner zurückkehren',
  switchRepo: 'Repository wechseln'
}
