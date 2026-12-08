"""AWS Bedrock sign-in for the GUI. A sign-in spans several env vars plus ``bedrock.region`` and
needs a SigV4 check, which ``PUT /api/env`` and ``/api/providers/validate`` cannot express."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter
from pydantic import BaseModel

from hermes_cli import bedrock_connect
from hermes_cli.web_routers._common import (
    _config_profile_scope, client_error, config_scoped_to_thread, config_write_scope, http_failure,
)

router = APIRouter()


class BedrockSignIn(BaseModel):
    method: bedrock_connect.SignInMethod
    region: str
    aws_profile: str = ""
    access_key_id: str = ""
    secret_access_key: str = ""
    session_token: str = ""
    api_key: str = ""

    def parsed(self) -> bedrock_connect.SignIn:
        return bedrock_connect.SignIn(
            method=self.method, region=self.region.strip(), profile=self.aws_profile.strip(),
            access_key_id=self.access_key_id.strip(), secret_access_key=self.secret_access_key.strip(),
            session_token=self.session_token.strip(), api_key=self.api_key.strip())


def _refused(message: str) -> dict[str, Any]:
    return {"ok": False, "message": client_error(message), "warning": "", "model": ""}


def _connect(sign_in: bedrock_connect.SignIn, profile: Optional[str]) -> dict[str, Any]:
    check = bedrock_connect.check_sign_in(sign_in)
    if check.error:
        return _refused(check.error)
    warnings = [check.warning, bedrock_connect.install_claude_sdk()]
    # The write lock is taken only here: the check and the install above can take minutes.
    with config_write_scope(profile):
        bedrock_connect.save_sign_in(sign_in)
    # A fresh scope: the request's own secret snapshot predates the save.
    with _config_profile_scope(profile):
        model = bedrock_connect.default_model(bedrock_connect.discovered_models(sign_in.region))
    return {"ok": True, "message": "", "warning": client_error(" ".join(w for w in warnings if w)), "model": model}


@router.get("/api/providers/bedrock")
async def get_bedrock_status(profile: Optional[str] = None):
    with http_failure("GET /api/providers/bedrock failed", 500, detail="Could not read the Bedrock settings"):
        return await config_scoped_to_thread(profile, bedrock_connect.status)


@router.post("/api/providers/bedrock")
async def connect_bedrock(body: BedrockSignIn, profile: Optional[str] = None):
    sign_in = body.parsed()
    problem = bedrock_connect.sign_in_problem(sign_in)
    if problem:
        return _refused(problem)
    with http_failure("POST /api/providers/bedrock failed", 500, detail="Could not save the Bedrock sign-in"):
        return await config_scoped_to_thread(profile, lambda: _connect(sign_in, profile))


@router.delete("/api/providers/bedrock")
async def disconnect_bedrock(profile: Optional[str] = None):
    def _run():
        with config_write_scope(profile):
            bedrock_connect.disconnect()
        return {"ok": True}

    with http_failure("DELETE /api/providers/bedrock failed", 500, detail="Could not disconnect Bedrock"):
        return await config_scoped_to_thread(profile, _run)
