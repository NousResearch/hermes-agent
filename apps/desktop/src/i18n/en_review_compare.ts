import type { ReviewCompareCopy } from './types_review_compare'

export const enReviewCompare: ReviewCompareCopy = {
  menu: 'Compare…',
  pastTurns: 'Past turns',
  noTurns: 'No turns recorded in this folder yet',
  turnNotRecorded: prompt => `${prompt} (not recorded)`,
  untitledTurn: 'Turn without a prompt',
  chooseBase: 'Branch, tag or commit…',
  refLabel: 'Compare with',
  refPlaceholder: 'release/1.2, v2.0 or a commit',
  modeMergeBase: 'Where this branch forked from it',
  modeCommit: 'That exact commit',
  compare: 'Compare',
  cancel: 'Cancel',
  errorInvalid: 'Enter a branch, tag or commit name.',
  errorUnknown: ref => `No branch, tag or commit named ${ref}.`,
  errorUnrelated: ref => `${ref} shares no history with this branch.`,
  pinnedTurn: prompt => `Turn: ${prompt}`,
  pinnedTarget: (ref, sha) => `Since ${ref} (${sha})`,
  range: (base, head) => `${base} → ${head}`,
  readOnly: 'Read-only',
  committedDuringTurn: 'Includes commits made during this turn.',
  changedBeforeTurn: 'Files changed outside the agent before this turn started; those edits are not shown.',
  movedSameBase: (ref, target) => `${ref} has moved to ${target}; the comparison base is unchanged.`,
  movedNewBase: (ref, sha) => `${ref} has moved; its base would now be ${sha}. Still showing the pinned base.`,
  baseMoved: (ref, sha) => `This branch's merge base with ${ref} is now ${sha}. Still showing the pinned base.`,
  tipMoved: head => `HEAD has moved to ${head}. Still showing the pinned tip.`,
  refGone: ref => `${ref} no longer resolves. Still showing the pinned base.`,
  useNewBase: 'Use new base',
  useNewTip: 'Include new commits',
  unavailable:
    'This range is no longer available: git has cleaned up its snapshot. Nothing else is shown in its place.',
  clear: 'Clear comparison',
  askReview: 'Ask the agent to review',
  askReviewPrompt: (repo, base, head, what) =>
    `Review ${what} in ${repo}: the changes from ${base} to ${head} (git diff ${base} ${head}). Read-only: do not modify any files. Criteria: `
}
