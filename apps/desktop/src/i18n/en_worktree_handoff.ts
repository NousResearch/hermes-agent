import type { WorktreeHandoffCopy } from './types_worktree_handoff'

export const enWorktreeHandoff: WorktreeHandoffCopy = {
  moveToMain: 'Move work to main checkout',
  moveBack: name => `Move work back to ${name}`,
  titleToMain: 'Move work to the main checkout',
  description: (branch, to) =>
    `Checks out ${branch} in ${to} with its uncommitted changes, then moves this chat there. The folder it leaves is left clean.`,
  thisCommit: 'this commit',
  ahead: count => (count === 1 ? '1 commit ahead' : `${count} commits ahead`),
  changes: count => (count === 1 ? '1 uncommitted change moves with it' : `${count} uncommitted changes move with it`),
  noChanges: 'No uncommitted changes',
  stagedKept: 'Staged changes stay staged.',
  ignoredStay: 'Ignored files (like .env and build output) stay where they are.',
  status: { added: 'new', deleted: 'deleted', modified: 'modified', untracked: 'untracked' },
  checking: 'Checking both checkouts…',
  checkFailed: 'Could not check the checkouts',
  move: 'Move work',
  moving: 'Moving…',
  blockDestinationDirty: where =>
    `${where} has uncommitted changes. Commit or stash them there, then move again. Nothing was changed.`,
  blockOverlap: paths => `Changed in both places: ${paths}`,
  blockOperation: (where, operation) => `A ${operation} is in progress in ${where}. Finish or abort it first.`,
  blockHandoffRunning:
    'Another Hermes window is still moving work in this repository. Wait for it to finish, then try again. Nothing was changed.',
  blockLocked: where => `Git is busy in ${where} (index.lock). Wait for it to finish, then try again.`,
  blockDifferentRepo: 'These folders belong to different repositories.',
  blockSameCheckout: 'This chat already works in that checkout.',
  blockNoCommit: 'This checkout has no commits yet.',
  blockBusyChat: 'A chat is still working in one of these folders. Wait for it to finish.',
  movedTitle: 'Work moved',
  movedBody: (branch, to) => `${branch} and its changes are now in ${to}.`,
  unwoundTitle: 'Nothing was moved',
  unwoundBody: reason => `The move failed and both checkouts were put back as they were. ${reason}`,
  unwindFailedTitle: 'The move stopped partway',
  unwindFailedBody: (ref, where) =>
    `Your work is saved at ${ref}. To restore it in ${where}, run: git restore --source=${ref} --worktree -- .`,
  rebindFailedTitle: 'Work returned',
  rebindFailedBody: 'The chat could not switch folders, so the work was moved back to where it was.',
  returnFailedTitle: 'Work could not be moved back',
  returnFailedBody: (where, reason) =>
    `The chat could not switch folders, and moving the work back failed. Your work is still in ${where}. ${reason}`,
  seedToggle: 'Bring uncommitted changes',
  seedHint: 'Copies the checked files into the new worktree. This checkout is not changed.',
  seedUntrackedHint: 'New files are copied only when you check them. Ignored files are never copied.',
  seedNone: 'No uncommitted changes in this checkout.',
  seedCount: (selected, total) => `${selected} of ${total} files`,
  seedConflict: 'The checked changes do not apply cleanly to this base, so no worktree was created.'
}
