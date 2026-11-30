from __future__ import annotations

import contextvars
import json
import logging
import secrets
import time
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

logger = logging.getLogger("plugins.chat_import")

EVENT = "chat_import.error"
MESSAGE_LIMIT = 300

STEP_UPLOAD_READ = "upload_read"
STEP_MANIFEST_READ = "manifest_read"
STEP_ARCHIVE_READ = "archive_read"
STEP_UPLOAD_LOOKUP = "upload_lookup"
STEP_JOB_LOOKUP = "job_lookup"
STEP_SESSION_DB = "session_db"
STEP_SESSION_IMPORT = "session_import"
STEP_UNITALK_SESSION = "unitalk_session"
STEP_UNITALK_CONFIG = "unitalk_config"
STEP_CONVEX_REQUEST = "convex_request"

request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("chat_import_request_id", default=None)


def new_request_id() -> str:
    return f"hermes_{secrets.token_hex(8)}"


def _is_expected(status_code: int) -> bool:
    return 400 <= status_code < 500 and status_code not in (401, 403)


def log_failure(fields: dict[str, Any], *, expected: bool = False) -> None:
    event = {"evt": EVENT, **fields, "requestId": request_id.get()}
    logger.log(logging.INFO if expected else logging.WARNING, "%s %s", EVENT, json.dumps(event))


class ImportFailure(HTTPException):
    def __init__(
        self, status_code: int, detail: Any, step: str, *, service: str | None = None, cause: str | None = None
    ) -> None:
        super().__init__(status_code=status_code, detail=detail)
        self.step = step
        self.service = service
        self.cause = cause

    def trace(self) -> dict[str, Any]:
        fields = (("step", self.step), ("service", self.service), ("requestId", request_id.get()))
        return {key: value for key, value in fields if value}

    def message(self) -> str:
        detail = self.detail.get("error") if isinstance(self.detail, dict) else self.detail
        text = f"{detail}: {self.cause}" if self.cause else str(detail)
        return text[:MESSAGE_LIMIT]


class TracedRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()
        route = f"{'/'.join(sorted(self.methods))} {self.path}"

        async def traced(request: Request):
            token = request_id.set(new_request_id())
            started = time.monotonic()
            try:
                return await handler(request)
            except ImportFailure as failure:
                log_failure(
                    {
                        "route": route,
                        "status": failure.status_code,
                        **failure.trace(),
                        "message": failure.message(),
                        "ms": int((time.monotonic() - started) * 1000),
                    },
                    expected=_is_expected(failure.status_code),
                )
                return JSONResponse({"detail": failure.detail, **failure.trace()}, status_code=failure.status_code)
            finally:
                request_id.reset(token)

        return traced
