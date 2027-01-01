"""Print a reviewable model_aliases snippet for an existing loopback router."""
import argparse
import http.client
import json
import re


MAX_BYTES = 4 * 1024 * 1024


def fetch_models(port: int) -> list:
    # Direct connection: no proxy settings, redirects or inherited credentials.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/v1/models")
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"/v1/models returned HTTP {response.status}")
        raw = response.read(MAX_BYTES + 1)
    finally:
        conn.close()
    if len(raw) > MAX_BYTES:
        raise ValueError("model catalog exceeds 4 MiB")
    payload = json.loads(raw)
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        raise ValueError("expected a non-empty /v1/models data array")
    return data


def aliases_for(models: list, port: int) -> dict:
    aliases = {}
    for entry in models:
        model = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9_.+:/-]{1,256}", model):
            raise ValueError("unsupported or missing model ID; configure aliases manually")
        slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
        if not slug:
            raise ValueError("model ID has no usable alias characters")
        key = f"shared-{slug}"
        if key in aliases and aliases[key]["model"] != model:
            raise ValueError(f"multiple model IDs map to {key}; configure aliases manually")
        aliases[key] = {
            "model": model,
            "provider": "custom",
            "base_url": f"http://127.0.0.1:{port}/v1",
            # Explicit non-secret placeholder, not a credential from the active provider.
            "api_key": "local-only",
        }
    return aliases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True, help="Trusted local router port")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    try:
        aliases = aliases_for(fetch_models(args.port), args.port)
    except (ValueError, OSError, http.client.HTTPException, RecursionError) as exc:
        parser.error(f"cannot read local models: {exc}")
    # A JSON flow mapping is also YAML. Quote IDs like "off" even on YAML 1.1.
    print("model_aliases:")
    for name, entry in sorted(aliases.items()):
        print(f"  {name}: {json.dumps(entry)}")


if __name__ == "__main__":
    main()
