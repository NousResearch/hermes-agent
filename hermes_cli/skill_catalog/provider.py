"""Experimental synchronous catalog contract; providers own review and effects."""


class SkillCatalogProvider:
    """Methods receive core-stamped plain data and return an ok/data or error envelope.

    Honor context.deadline_ms cooperatively. Publish skill files and their
    .hermes-catalog.json marker together under tools.skill_usage.skill_file_lock.
    Review/confirm own exact consent, durable retries and pending-operation resume.
    """

    name = ""
    label = ""
    implementation_revision = ""

    def availability(self, request: dict) -> dict:
        return {"ok": True, "data": {"state": "ready", "message": ""}}

    def search(self, request: dict) -> dict:
        return self._unsupported()

    inspect = search
    installed = search
    check = search
    review = search
    confirm = search

    @staticmethod
    def _unsupported() -> dict:
        return {"ok": False, "error": {"code": "unsupported", "message": "Method is unsupported."}}
