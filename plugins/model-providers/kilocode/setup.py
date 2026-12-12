"""Kilo's model setup offers OAuth without changing the existing API-key flow."""

from . import oauth  # ty: ignore[import-not-found]


GATEWAY = oauth.GATEWAY
PROVIDER = oauth.PROVIDER


def model_setup(config, current_model, args):
    from agent.credential_pool import AUTH_TYPE_OAUTH, load_pool
    from hermes_cli.auth import PROVIDER_REGISTRY, _resolve_api_key_provider_secret
    from hermes_cli.auth_constants import AuthError, httpx
    from hermes_cli.model_setup import note_setup_failure, persist_model_selection
    from hermes_cli.model_setup_flows import _model_flow_api_key_provider
    from hermes_cli.model_setup_flows_common import _ask, _pick_model_or_prompt
    from hermes_cli.runtime_provider import oauth_credential_pool

    print("\nChoose Kilo authentication:\n"
          "  1. Use existing credentials\n  2. Sign in with Kilo\n  3. Use API key\n  4. Cancel")
    choice = _ask("Choice [1/2/3/4]: ", raw=True)
    if choice not in ("1", "2", "3"):
        return
    try:
        if choice == "2":
            entry = oauth.sign_in(args)
            if entry is None:
                return
        elif choice == "1":
            model = config.get("model")
            key, _ = _resolve_api_key_provider_secret(PROVIDER, PROVIDER_REGISTRY[PROVIDER])
            if key and isinstance(model, dict) and model.get("provider") == PROVIDER and model.get("auth_mode") == "api_key":
                pool = None
            else:
                pool = oauth_credential_pool(load_pool(PROVIDER), AUTH_TYPE_OAUTH)
            entry = pool.select(model=current_model) if pool else None
            if entry is None:
                if key:
                    _model_flow_api_key_provider(config, PROVIDER, current_model, auth_mode="api_key")
                else:
                    print("No usable Kilo credentials. Sign in with Kilo or use an API key.")
                    note_setup_failure("auth")
                return
        else:
            _model_flow_api_key_provider(config, PROVIDER, current_model, auth_mode="api_key")
            return
        with oauth._client() as client:
            response = client.get(f"{GATEWAY}/models", headers={"Authorization": f"Bearer {entry.access_token}"})
            response.raise_for_status()
            rows = oauth._json(response).get("data")
        models = [row["id"] for row in rows if isinstance(row, dict) and isinstance(row.get("id"), str)
                  and row["id"].strip()] if isinstance(rows, list) else []
        if not models:
            print("No Kilo models were returned. No model was changed.")
            note_setup_failure("no_models")
            return
    except (AuthError, httpx.HTTPError, OSError) as exc:
        if isinstance(exc, AuthError):
            print(f"Kilo setup failed: {exc}")
        else:
            print("Kilo setup could not load models or save credentials. No model was changed.")
        note_setup_failure("auth")
        return
    selected = _pick_model_or_prompt(models, "Model name: ", current_model=current_model)
    if selected:
        persist_model_selection(selected, PROVIDER, base_url=GATEWAY, api_mode="chat_completions", auth_mode="oauth")
        print(f"Default model set to: {selected} (via Kilo)")
