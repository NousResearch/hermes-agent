"""Session keys whose live YOLO bypass came from the launch (``hermes --yolo``), not from ``/yolo``.

A gateway-owned session keeps both in ``approval.gate._session_yolo``. They differ in reach: a launch covers
subagents routed to another profile, as process ``--yolo`` does, while ``/yolo`` covers its own chat only.
A key listed here grants nothing by itself: the bypass must also be live, so ``/yolo`` off revokes both.
"""

sessions: set[str] = set()
