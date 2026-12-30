"""What a FAL video job will cost, asked of the server that bills it just before the job is submitted.

The managed route asks the Nous gateway (``POST /estimate``, the price the account is charged); a user's own
``FAL_KEY`` asks fal with that account's prices. No price is kept or guessed here: a job the server cannot price
is "price unknown". At ``ASK_AT_USD`` or more, or when the price is unknown, the person is asked first
(``approval.spend_card``). A gateway without the route yet changes nothing.
"""

from __future__ import annotations

import functools
import logging
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, ROUND_UP, Decimal, InvalidOperation
from typing import Any, Callable, Optional

from agent.video_gen_provider import error_response

from .media_ops import INFINITALK_FPS

logger = logging.getLogger(__name__)

ASK_AT_USD = Decimal(1)
ESTIMATE_TIMEOUT_SECONDS = 20.0
FAL_ESTIMATE_URL = "https://api.fal.ai/v1/models/pricing/estimate?expand=account_pricing"
_NO_ROUTE_STATUSES = frozenset({400, 404, 405, 501})
_PREFIXES = {"exact": "", "approximate": "about ", "up_to": "up to "}


@dataclass(frozen=True)
class Quote:
    """One job's price. ``cost`` is None when the server could not price it."""

    status: str = "unavailable"
    cost: Optional[Decimal] = None
    remaining: Optional[Decimal] = None

    @property
    def needs_yes(self) -> bool:
        return self.cost is None or self.cost >= ASK_AT_USD

    def text(self) -> str:
        """``$2.58``, ``about $13``, ``up to $15.92`` or ``price unknown``."""
        if self.cost is None:
            return "price unknown"
        if self.status == "approximate" and self.cost >= 10:
            return f"about ${self.cost.quantize(Decimal(1), ROUND_HALF_UP):,}"
        # A ceiling rounds up, so the bill can never pass the figure shown.
        return _PREFIXES[self.status] + _usd(self.cost, ROUND_UP if self.status == "up_to" else ROUND_HALF_UP)


class Declined(Exception):
    """The job was not approved, so it was never submitted. ``str()`` tells the agent what happened."""

    def __init__(self, message: str, result: dict[str, Any]):
        super().__init__(message)
        self.result = result


@dataclass
class _Job:
    """One ``generate()`` call: the prices of what it submitted, and an upscale the user turned down."""

    upscale: bool = False
    prices: dict[str, Quote] = field(default_factory=dict)
    upscale_declined: str = ""


_job: ContextVar[Optional[_Job]] = ContextVar("fal_video_job", default=None)


def _usd(amount: Decimal, rounding: str = ROUND_HALF_UP) -> str:
    return f"${amount.quantize(Decimal('0.01'), rounding):,}"


def _amount(value: Any) -> Optional[Decimal]:
    """A non-negative decimal string (or number), else None."""
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() and amount >= 0 else None


def _managed_quote(body: dict[str, Any]) -> Quote:
    cost, status, remaining = _amount(body.get("cost_usd")), body.get("status"), _amount(body.get("remaining_usd"))
    return Quote(status, cost, remaining) if cost is not None and status in _PREFIXES else Quote(remaining=remaining)


def _direct_quote(body: dict[str, Any]) -> Quote:
    """fal's own answer. ``partial`` leaves out a part fal cannot predict, so it is not a price."""
    item = body["items"][0]
    cost = _amount(item.get("cost_total"))
    if item.get("status") != "complete" or cost is None:
        return Quote()
    exact = all(part.get("confidence") == "exact" for part in (item.get("per_request") or {}).get("components") or [{}])
    return Quote("exact" if exact else "approximate", cost)


def quote(endpoint: str, arguments: dict[str, Any], gateway: Any) -> Optional[Quote]:
    """The price of exactly this submit body, or None when the managed gateway has no estimate route."""
    import httpx  # health: allow PLC0415 -- keeps plugin discovery light
    from tools.tool_backend_helpers import fal_key
    job = {"endpoint_id": endpoint, "input": arguments}
    if gateway is None:
        url, key, payload = FAL_ESTIMATE_URL, fal_key(), {"items": [job]}
    else:
        url, key, payload = f"{gateway.gateway_origin.rstrip('/')}/estimate", gateway.nous_user_token, job
    try:
        response = httpx.post(url, json=payload, headers={"Authorization": f"Key {key}"}, timeout=ESTIMATE_TIMEOUT_SECONDS)
        if gateway is not None and response.status_code in _NO_ROUTE_STATUSES:
            return None
        response.raise_for_status()
        return (_direct_quote if gateway is None else _managed_quote)(response.json())
    except (httpx.HTTPError, ValueError, LookupError, TypeError, AttributeError) as exc:  # unreachable, refused or unreadable
        logger.warning("FAL price estimate unavailable (endpoint=%s): %s", endpoint, type(exc).__name__)
        return Quote()


def _seconds(arguments: dict[str, Any]) -> str:
    if frames := arguments.get("num_frames"):  # only the avatar endpoint takes frames
        return f"{round(frames / INFINITALK_FPS)}s"
    raw = str(arguments.get("duration") or "").removesuffix("s")
    return f"{raw}s" if raw.isdigit() else "default length"


def _card_text(price: Quote, name: str, arguments: dict[str, Any], *, is_upscale: bool) -> str:
    if is_upscale:
        what = f"{arguments.get('upscale_factor')}x upscale of the finished clip ({name})"
    else:
        what = ", ".join((name, _seconds(arguments), str(arguments.get("resolution") or "default resolution")))
    lines = [f"{price.text()[0].upper()}{price.text()[1:]} for {what}." if price.cost is not None else f"Price unknown: {what}."]
    if price.remaining is not None:
        lines.append(f"You have {_usd(price.remaining)} left.")
    if not is_upscale and (job := _job.get()) is not None and job.upscale:
        lines.append("The upscale is priced separately when the clip is ready.")
    return "\n".join(lines)


_NOT_STARTED = {
    "denied": "The user said no to this price",
    "timeout": "The user did not answer the price question in time",
}


def authorize(endpoint: str, arguments: dict[str, Any], gateway: Any, *, name: str, is_upscale: bool) -> None:
    """Price this submit and, when it is expensive or unpriced, ask the person. Raises ``Declined`` on anything but
    a yes, and when the call was stopped meanwhile. Called once per job, ahead of the submit and its retries."""
    _price_and_ask(endpoint, arguments, gateway, name=name, is_upscale=is_upscale)
    from tools.context import call_abandoned, is_interrupted  # health: allow PLC0415 -- keeps plugin discovery light
    abandoned = call_abandoned.get()
    if is_interrupted() or (abandoned is not None and abandoned.is_set()):
        raise Declined("Stopped before the video started, so nothing was charged. Do not retry it unless the user asks.", {})


def _price_and_ask(endpoint: str, arguments: dict[str, Any], gateway: Any, *, name: str, is_upscale: bool) -> None:
    price = quote(endpoint, arguments, gateway)
    if price is None:
        return
    if (job := _job.get()) is not None:
        job.prices["upscale_price" if is_upscale else "price"] = price
    if not price.needs_yes:
        return
    from approval.spend_card import ask_spend  # health: allow PLC0415 -- the gate reads profile config on import
    result = ask_spend(display_target="<video_generate> (start a paid video)",
                       description=_card_text(price, name, arguments, is_upscale=is_upscale))
    if result is None or result.get("approved"):
        return
    why = _NOT_STARTED.get(str(result.get("outcome")), "The price question was not approved")
    reason = f' Their reason: "{result["deny_reason"]}".' if result.get("deny_reason") else ""
    raise Declined(f"{why} ({price.text()}), so it was not started and nothing was charged.{reason} Do not retry it or start "
                   "another version unless the user asks.", result)


def decline_upscale(exc: Declined) -> None:
    """Keep the finished clip and remember, for the result, that its upscale was turned down."""
    if (job := _job.get()) is not None:
        job.upscale_declined = str(exc)
        job.prices.pop("upscale_price", None)  # never submitted, so it cost nothing


def priced(generate: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Wrap ``generate()``: its result names what the job cost, and a decline is reported as a decline."""

    @functools.wraps(generate)
    def wrapped(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        job = _Job(upscale=bool(kwargs.get("upscale")))
        token = _job.set(job)
        try:
            result = generate(self, prompt, **kwargs)
        except Declined as exc:
            summary = exc.result.get("user_summary")
            return {**error_response(error=str(exc), error_type="user_declined", provider="fal", model=kwargs.get("model") or "",
                                     prompt=prompt), "declined": True, **({"user_summary": summary} if summary else {})}
        finally:
            _job.reset(token)
        if not result.get("success"):
            return result
        left = next((q.remaining for q in job.prices.values() if q.remaining is not None), None)
        return {**result, **{key: q.text() for key, q in job.prices.items()},
                **({"balance_before": _usd(left)} if left is not None else {}),
                **({"upscale_declined": job.upscale_declined} if job.upscale_declined else {})}

    return wrapped
