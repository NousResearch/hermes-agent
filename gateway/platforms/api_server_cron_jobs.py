"""Cron job edit door of the API server: ``PATCH /api/jobs/{job_id}`` and the shared job response.

Split out of ``gateway/platforms/api_server.py``. Store callables and helpers are read from the
facade at call time, so ``patch("gateway.platforms.api_server._cron_update")`` keeps intercepting.
"""
import logging
import uuid

from aiohttp import web

logger = logging.getLogger("gateway.platforms.api_server")


def job_response(adapter, fn, job_id: str, *, notify: bool, invalid_input=()) -> web.Response:
    """Run ``fn(job_id)``: 404 when falsy, else ``{"job": ...}``; an ``invalid_input`` exception
    -> 400 (the client's value was rejected), any other -> 500."""
    from gateway.platforms import api_server as facade
    try:
        job = fn(job_id)
        if not job:
            return web.json_response({"error": "Job not found"}, status=404)
        if notify:
            facade._notify_cron_provider_jobs_changed()
        return web.json_response({"job": job})
    except invalid_input as e:
        return web.json_response({"error": str(e)}, status=400)
    except Exception as e:  # the HTTP boundary: a redacted 500, the traceback stays in the log
        logger.warning("Cron jobs API store call failed for job %s", job_id, exc_info=True)
        return adapter._cron_error_response(e)


def _invalid_update(adapter, sanitized: dict):
    """The 400 for a PATCH value the handler can judge itself, else None."""
    if not sanitized:
        return web.json_response({"error": "No valid fields to update"}, status=400)
    for key in ("name", "prompt", "schedule"):
        if key in sanitized and not isinstance(sanitized[key], str):
            return web.json_response({"error": f"{key.capitalize()} must be a string"}, status=400)
    if "name" in sanitized and len(sanitized["name"]) > adapter._MAX_NAME_LENGTH:
        return web.json_response({"error": f"Name must be ≤ {adapter._MAX_NAME_LENGTH} characters"}, status=400)
    return adapter._validate_cron_prompt(sanitized["prompt"]) if "prompt" in sanitized else None


async def handle_update_job(adapter, request: web.Request) -> web.Response:
    """PATCH /api/jobs/{job_id}: a rejected value is a 400 ``{"error": ...}`` as on POST, never a 500."""
    from gateway.platforms import api_server as facade
    job_id, err = adapter._cron_request_guard(request, need_job_id=True)
    if err is not None:
        return err
    try:
        body = await request.json()
    except ValueError as e:  # malformed JSON, as on POST
        return web.json_response({"error": str(e)}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"error": "Request body must be a JSON object"}, status=400)
    # Whitelist allowed fields to prevent arbitrary key injection
    sanitized = {k: v for k, v in body.items() if k in adapter._UPDATE_ALLOWED_FIELDS}
    invalid = _invalid_update(adapter, sanitized)
    if invalid is not None:
        return invalid
    # The store's ValueError is a rejected value (zone, schedule, repeat): 400 like POST.
    cron_update = facade._cron_update
    if cron_update is None:
        return web.json_response({"error": "Cron module not available"}, status=501)
    return job_response(adapter, lambda jid: cron_update(jid, sanitized), job_id, notify=True,
                        invalid_input=ValueError)


async def handle_inspect_job_control(adapter, request: web.Request) -> web.Response:
    """Inspect the exact-ID state used by the guarded control endpoint."""
    from cron.jobs_control import JobControlNotFound, inspect_job_exact

    job_id, err = adapter._cron_request_guard(request, need_job_id=True)
    if err is not None:
        return err
    try:
        return web.json_response(inspect_job_exact(job_id))
    except JobControlNotFound:
        return web.json_response({"error": "Job not found"}, status=404)
    except Exception as exc:
        logger.warning("Cron control inspection failed for job %s", job_id, exc_info=True)
        return adapter._cron_error_response(exc)


def _control_body_error(body) -> web.Response | None:
    if not isinstance(body, dict):
        return web.json_response({"error": "Request body must be a JSON object"}, status=400)
    required = {"action", "expectedState", "occurrenceId"}
    if set(body) != required:
        return web.json_response(
            {"error": "Body must contain only action, expectedState, and occurrenceId"},
            status=400,
        )
    if (
        not isinstance(body["action"], str)
        or body["action"] not in {"pause", "resume"}
    ):
        return web.json_response({"error": "action must be 'pause' or 'resume'"}, status=400)
    if (
        not isinstance(body["expectedState"], str)
        or body["expectedState"] not in {"active", "paused"}
    ):
        return web.json_response(
            {"error": "expectedState must be 'active' or 'paused'"}, status=400)
    required_expected = "active" if body["action"] == "pause" else "paused"
    if body["expectedState"] != required_expected:
        return web.json_response(
            {"error": f"action requires expectedState {required_expected!r}"}, status=400)
    occurrence_id = body["occurrenceId"]
    if not isinstance(occurrence_id, str):
        return web.json_response({"error": "occurrenceId must be a UUID"}, status=400)
    try:
        parsed = uuid.UUID(occurrence_id)
    except (ValueError, AttributeError):
        return web.json_response({"error": "occurrenceId must be a UUID"}, status=400)
    if str(parsed) != occurrence_id:
        return web.json_response({"error": "occurrenceId must be a canonical UUID"}, status=400)
    body["occurrenceId"] = str(parsed)
    return None


async def handle_job_control(adapter, request: web.Request) -> web.Response:
    """Atomically apply an exact-ID pause/resume request and return its durable receipt."""
    from cron.jobs_control import (
        ExpectedStateConflict,
        InvalidControlTransition,
        JobControlNotFound,
        OccurrenceConflict,
        control_job_exact,
    )
    from gateway.platforms import api_server as facade

    job_id, err = adapter._cron_request_guard(request, need_job_id=True)
    if err is not None:
        return err
    try:
        body = await request.json()
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    invalid = _control_body_error(body)
    if invalid is not None:
        return invalid
    try:
        receipt = control_job_exact(
            job_id=job_id,
            occurrence_id=body["occurrenceId"],
            action=body["action"],
            expected_state=body["expectedState"],
        )
    except JobControlNotFound:
        return web.json_response({"error": "Job not found"}, status=404)
    except OccurrenceConflict:
        return web.json_response(
            {"error": "occurrenceId is already bound to a different request"}, status=409)
    except ExpectedStateConflict as exc:
        return web.json_response(
            {"error": "Job state does not match expectedState", "currentState": exc.actual_state},
            status=409,
        )
    except InvalidControlTransition as exc:
        return web.json_response({"error": str(exc)}, status=409)
    except Exception as exc:
        logger.warning("Cron control failed for job %s", job_id, exc_info=True)
        return adapter._cron_error_response(exc)
    if not receipt["replay"]:
        facade._notify_cron_provider_jobs_changed()
    return web.json_response({"receipt": receipt})
