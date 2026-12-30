"""The non-interactive contexts (cron, ``-q``, unattended platforms and turns) an approval can be needed in.

Which contexts are active is ``approval.gate._unattended_contexts``; this module holds what each one is
called, which ``approvals.<ctx>_mode`` key decides it, and the text every gate uses to explain it.
"""

from dataclasses import dataclass

from approval import context as approval_context


@dataclass(frozen=True)
class Unattended:
    """One non-interactive context and the text every gate uses to explain it."""
    name: str       # "single_query" | "cron" | "unattended"
    cfg_key: str    # approvals.<cfg_key>: approve|ask|deny
    clause: str     # "why nobody can approve" (lower-case sentence fragment)
    scope: str      # "in cron jobs" — completes "To allow ... {scope}"
    trust: str      # execute_code: "approve only if {trust}"
    # A person typed this turn's request and only cannot answer a prompt (-q). Hermes itself started
    # every other context's turn (cron, an unattended platform, a wake), so only those refuse a remote
    # repository write the person never asked for.
    person_asked: bool = False

    def mode(self) -> str:
        # Looked up on the defining module at call time so tests patching the getters keep working.
        return getattr(approval_context, f"_get_{self.name}_approval_mode")()

    def block_message(self, subject: str, *, noun: str, advice: str) -> str:
        return (f"BLOCKED: {subject} but {self.clause}. {advice} To allow {noun} {self.scope}, set "
                f"approvals.{self.cfg_key}: approve in config.yaml.")

    @property
    def exec_tail(self) -> str:
        return (f"{self.clause[0].upper()}{self.clause[1:]}. Use normal tools "
                f"instead, or set approvals.{self.cfg_key}: approve only if {self.trust}.")


SINGLE_QUERY_CTX = Unattended(
    "single_query", "single_query_mode",
    "single-query mode (-q) runs without a user present to approve it",
    "in single-query mode", "this single-query run is intentionally trusted", person_asked=True,
)
# A person asked only when no Hermes turn launched the request: a `chat -q` a Kanban wake,
# background process or delegate ran, or a Kanban worker, is that turn's request, not theirs.
HERMES_LAUNCHED_SINGLE_QUERY_CTX = Unattended(
    "single_query", "single_query_mode",
    "this one-shot run (-q or -z) was started by a Hermes turn, not by a user present to approve it",
    "in single-query mode", "this single-query run is intentionally trusted",
)
CRON_CTX = Unattended(
    "cron", "cron_mode", "cron jobs run without a user present to approve it",
    "in cron jobs", "this cron profile is intentionally trusted",
)


def asking_surface(contexts: list[Unattended]) -> str | None:
    """The first context that pauses on the approval transport (``ask``), once no context denies."""
    return next((ctx.name for ctx in contexts if ctx.mode() == "ask"), None)
