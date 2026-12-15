import type { PrChecksCopy } from './types_pr_checks'

export const enPrChecks: PrChecksCopy = {
  pr: n => `PR #${n}`,
  incomplete: 'Check list may be incomplete. Open the PR to verify.',
  counts: (p, s) => `${p} passed · ${s} skipped or neutral`,
  passing: total => (total === 1 ? '1 check passed' : `All ${total} checks passed`),
  failing: (failed, total) => `${failed} of ${total} checks failed`,
  pending: (pending, total) => `${pending} of ${total} checks running`,
  none: 'No checks reported',
  unknown: "Checks unknown: GitHub CLI (gh) isn't answering or isn't signed in",
  outdated: sha => `Checks are for ${sha}; push to check your latest commit`,
  refresh: 'Refresh checks',
  openLog: name => `Open the ${name} log`,
  moreFailed: n => `+${n} more`
}
