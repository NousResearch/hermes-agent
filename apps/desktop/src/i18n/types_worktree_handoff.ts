/** Copy for moving work between a worktree and the main checkout, and for seeding a new worktree. */
export interface WorktreeHandoffCopy {
  moveToMain: string
  moveBack: (name: string) => string
  titleToMain: string
  description: (branch: string, to: string) => string
  thisCommit: string
  ahead: (count: number) => string
  changes: (count: number) => string
  noChanges: string
  stagedKept: string
  ignoredStay: string
  status: { added: string; deleted: string; modified: string; untracked: string }
  checking: string
  checkFailed: string
  move: string
  moving: string
  blockDestinationDirty: (where: string) => string
  blockOverlap: (paths: string) => string
  blockOperation: (where: string, operation: string) => string
  blockLocked: (where: string) => string
  blockHandoffRunning: string
  blockDifferentRepo: string
  blockSameCheckout: string
  blockNoCommit: string
  blockBusyChat: string
  movedTitle: string
  movedBody: (branch: string, to: string) => string
  unwoundTitle: string
  unwoundBody: (reason: string) => string
  unwindFailedTitle: string
  unwindFailedBody: (ref: string, where: string) => string
  rebindFailedTitle: string
  rebindFailedBody: string
  returnFailedTitle: string
  returnFailedBody: (where: string, reason: string) => string
  seedToggle: string
  seedHint: string
  seedUntrackedHint: string
  seedNone: string
  seedCount: (selected: number, total: number) => string
  seedConflict: string
}
