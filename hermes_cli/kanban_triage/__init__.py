"""What may take a card out of the Triage column.

- ``hold``: which cards wait for a person (the unblock-loop breaker parked them), and what a sweep may take
- ``manual``: ``promote_triage_task``, one card promoted by hand (``kanban_promote``)
- ``promote``: ``specify_triage_task``, the atomic ``triage -> todo`` rewrite
- ``retry``: how long a card waits after a failed automatic decomposition

Import the modules directly: ``kanban_db`` needs ``hold`` while it is still loading.
"""
