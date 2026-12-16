"""/learn proposal review: stage lessons as exact diffs, save only the user-approved version.

Modules (import them directly; this facade has no behaviour and re-exports nothing):

- ``prompt``: the proposal-mode prompt for ``/learn --propose`` / ``--revise`` / ``--approve``.
- ``proposal``: :class:`~agent.learn.proposal.ProposalStore`, the versioned pending record and its
  approval check (version + digest); never writes a destination.
- ``review_turn``: the read-only runtime for a proposal turn, the review rendering and the
  ``/learn --approve`` save path.
- ``save``: the all-or-nothing writer for one approved proposal.

The open-ended ``/learn`` prompt builder stays in ``agent.learn_prompt``.
"""

__all__: list[str] = []
