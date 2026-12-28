"""Alibaba Cloud Model Studio (DashScope) account walls that arrive as a 400, 403 or 429.

Codes from the vendor's page: https://www.alibabacloud.com/help/en/model-studio/error-code (and its
Chinese edition). The key is accepted in every one of them, so none may read as a rejected key.
"""

from __future__ import annotations

from typing import Any, Optional

_OVERDUE = ("Your Alibaba Cloud account has an overdue payment or no balance, so it refuses model calls. Your API key "
            "is fine. Pay the balance, wait a few minutes for it to register, then send /retry.")
_FREE_QUOTA = ("The free quota for {model} is used up and your Alibaba Cloud account only allows free use. Your API "
               "key is fine. In the Model Studio console, turn off \"Free Quota Only\" to pay for further use (a new "
               "account must finish sign-up first), then send /retry.")
_BUDGET = ("The spending limit set in Model Studio's Budget Management is used up. Your API key is fine. Raise the "
           "budget or turn off \"stop at budget\" there, then send /retry.")

# Lowercased error code -> what the user is told.
_ACCOUNT_WALLS = {
    "arrearage": _OVERDUE, "prepaidbilloverdue": _OVERDUE, "postpaidbilloverdue": _OVERDUE,
    "allocationquota.freetieronly": _FREE_QUOTA, "budgetlimitexceeded": _BUDGET,
}


def classify_dashscope_account_error(error: Any, *, error_code: str, model: str, **_: Any) -> Optional[dict[str, Any]]:
    """``ProviderProfile.classify_api_error`` for the Alibaba profiles: a billing verdict, or None to decline."""
    copy = _ACCOUNT_WALLS.get((error_code or "").strip().lower())
    if copy is None:
        return None
    # Free quota is counted per model: the key still serves the account's other models, so it is not benched.
    return {"reason": "billing", "retryable": False, "should_fallback": True, "should_rotate_credential": copy is not _FREE_QUOTA,
            "error_context": {"display_message": copy.format(model=model or "this model")}}
