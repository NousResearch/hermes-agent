"""PR automation for the review pane on a remote gateway (twin of
``apps/desktop/electron/pr-automation-ops.ts``).

- ``gh_graphql``: the shared ``gh api graphql`` runner and repository slug, below the features.
- ``merge_policy``: repository merge policy and platform auto-merge. The only remote writes
  are the two auto-merge mutations; neither merges immediately, and a repository or PR that
  cannot queue the request is refused before any write.
- ``feedback``: the PR's submitted reviews, read only, returned as data for the client to quote.
"""

from hermes_cli.pr_automation.feedback import review_feedback
from hermes_cli.pr_automation.merge_policy import auto_merge_refusal, review_merge_policy, review_set_auto_merge

__all__ = ["auto_merge_refusal", "review_feedback", "review_merge_policy", "review_set_auto_merge"]
