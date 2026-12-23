"""Identify Signal sends that could have reached at least one recipient."""

UNCONFIRMED_MESSAGE = "Signal delivery is unconfirmed. Check the conversation before resending."


def may_have_reached_daemon(exc: Exception) -> bool:
    """A connect failure precedes the POST. A read or write failure can follow acceptance."""
    import httpx

    if isinstance(exc, httpx.HTTPStatusError):
        return not 400 <= exc.response.status_code < 500
    return not isinstance(exc, (
        httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError, httpx.UnsupportedProtocol,
    ))


def unconfirmed_send(data: object) -> bool:
    """Check recipient outcomes before interpreting a rate limit as permission to resend."""
    if not isinstance(data, dict) or ("result" in data) == ("error" in data):
        return True
    if "error" in data:
        error = data["error"]
        if not isinstance(error, dict) or not error:
            return True
        # signal-cli can include the original recipient results inside a JSON-RPC error.
        details = error.get("data")
        if not isinstance(details, dict) or "response" not in details:
            return False
        result = details["response"]
    else:
        result = data["result"]

    if not isinstance(result, dict):
        return True
    rows = result.get("results", [])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return True
    if not rows:
        return "error" not in data and not result.get("timestamp")
    if any(not row.get("type") and not isinstance(row.get("success"), bool) for row in rows):
        return True
    successes = [row.get("type") == "SUCCESS" or row.get("success") is True for row in rows]
    return any(successes) and ("error" in data or not all(successes))
