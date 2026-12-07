"""``hermes doctor``'s Web Surface & Sessions rows: who owns this home's chat sessions and, on a standalone
``hermes serve`` / ``hermes dashboard`` or ``dashboard.sessions: legacy``, the next step to the gateway's
Webapp. Read-only (:mod:`hermes_cli.serve_cutover`); adds no issue, so doctor's exit status is unchanged."""

from __future__ import annotations

from hermes_cli import serve_cutover
from hermes_cli.doctor_report import Finding, check_info, check_ok, check_warn, doctor_check


@doctor_check(on_error="Web surface", detail="(could not check: {e})")
def _check_web_surface(should_fix: bool, f: Finding) -> None:
    facts = serve_cutover.collect()
    if facts.verdict in (serve_cutover.CLOUD, serve_cutover.CLEAN):
        check_ok(serve_cutover.headline(facts))
        return
    if facts.verdict == serve_cutover.LEGACY:
        check_warn(serve_cutover.headline(facts))
        check_info("Mobile and Desktop do not share one session owner with the gateway in this mode.")
    else:
        check_ok(serve_cutover.headline(facts))
        check_info("The old service stays in place; its chat sessions run in the gateway.")
    check_info(serve_cutover.next_step(facts) or "")
