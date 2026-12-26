#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pass 2 — LLM-based contradiction detection (direct API call).

Usage:
    python check-memory-contradictions-llm.py [HERMES_HOME] [--out REPORT.md] [--dry-run]

Reads MEMORY.md + USER.md + extended/*.md, sends them to the configured LLM
provider (default model from config.yaml), and writes a markdown report listing
contradictions with sources. Exit 0 if none, 1 if found, 2 on error.

The report is a DETECTION aid: resolution is always human. The script never
edits memory files.
"""
import argparse
import http.client
import json
import os
import sys
import tempfile
import time
import urllib.request
import urllib.error
from pathlib import Path

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")

PROMPT_TEMPLATE = """You are a memory coherence auditor. Here is the persistent memory of an AI agent (index MEMORY.md/USER.md + detail files extended/).

Find CONTRADICTIONS between facts: two statements that cannot both be true (e.g. "OS: Windows 11" vs "OS: Windows 10", "never launch X" vs "launch X for tests", two different versions of the same tool, two different dates for the same event).

Rules:
- Report ONLY real contradictions, not mere phrasing differences, nor compatible pairs (e.g. "HIBP check shows no breach" vs "SFR leak" are compatible if the leak is not in HIBP).
- A nuance (e.g. "registry says Win10, Win32_OperatingSystem is authoritative") is NOT a contradiction if explicitly resolved.
- DO NOT ENTER A LONG CHAIN OF REASONING: decide fast. If the fragment is ambiguous or no obvious contradiction emerges, reply [] immediately. (Long reasoning loops on personal/ambiguous data and exhausts the output budget before emitting the JSON — verified 2026-10-13.)
- Cite the exact source (MEMORY.md, USER.md, extended/<file>.md) for each fact.
- Reply STRICTLY with a single valid JSON array, with NO other text before or after (no commentary, no explanation, no thinking). Format:
[{{"fait_a": "...", "source_a": "...", "fait_b": "...", "source_b": "...", "raison": "..."}}]
- If none: [] (and nothing else)

MEMORY TO AUDIT:
{memory}"""

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 400
MAX_RETRIES = 6
RETRY_BASE_DELAY = 20  # seconds — DeepSeek peak-hour latency


def load_config(hermes_home: Path) -> dict:
    """Return (provider, base_url, model, token) from config.yaml + auth.json."""
    cfg_path = hermes_home / "config.yaml"
    auth_path = hermes_home / "auth.json"
    provider = "nous"
    base_url = "https://inference-api.nousresearch.com/v1"
    # Default to glm-5.2: deepseek-v4-flash loops in hidden reasoning on
    # personal/ambiguous chunks (finish_reason=length, 100% reasoning_tokens,
    # empty content) and exhausts all retries — verified 2026-10-13. glm-5.2
    # returns clean JSON in ~12s. Any provider/model from config.yaml overrides.
    model = "z-ai/glm-5.2"
    token = None
    provider_from_config = False
    base_url_from_config = False
    model_prefixed = False

    if cfg_path.exists():
        import yaml
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        model_cfg = cfg.get("model") or {}
        if model_cfg.get("provider"):
            provider = model_cfg["provider"]
            provider_from_config = True
        if model_cfg.get("base_url"):
            base_url = model_cfg["base_url"]
            base_url_from_config = True
        model = model_cfg.get("model") or model
        # model may be "provider/model" — keep the full id for the API
        if "/" not in model and provider:
            model = f"{provider}/{model}"
            model_prefixed = True

    if auth_path.exists():
        auth = json.loads(auth_path.read_text(encoding="utf-8"))
        prov = auth.get("providers", {}).get(provider, {})
        token = prov.get("access_token") or prov.get("api_key")
        if token and not base_url_from_config and provider != "nous":
            # base_url is still the built-in Nous endpoint: never pair another
            # provider's token with it. Use that provider's own stored endpoint,
            # or refuse instead of sending its credential to a foreign host.
            provider_url = prov.get("inference_base_url") or prov.get("base_url")
            if not provider_url:
                raise KeyError(
                    f"config.yaml sets model.provider='{provider}' without model.base_url, "
                    f"and auth.json stores no endpoint for it — refusing to send "
                    f"'{provider}' credentials to the default base_url ({base_url}). "
                    f"Set model.base_url."
                )
            base_url = provider_url
        if not token:
            # fall back to active_provider
            active = auth.get("active_provider")
            if active:
                prov = auth.get("providers", {}).get(active, {})
                token = prov.get("access_token") or prov.get("api_key")
                if token and active != provider:
                    # Never attach one provider's token to another provider's
                    # base_url/model: resolve the endpoint that belongs to the
                    # provider whose token we are about to send, or refuse.
                    active_url = prov.get("inference_base_url") or prov.get("base_url")
                    if provider_from_config or base_url_from_config or not active_url:
                        raise KeyError(
                            f"no access token for provider '{provider}' in auth.json; "
                            f"active_provider is '{active}' (a different provider) — "
                            f"refusing to send '{active}' credentials to the '{provider}' "
                            f"base_url ({base_url}). Authenticate '{provider}', or point "
                            f"model.provider/model.base_url at '{active}'."
                        )
                    base_url = active_url
                    if "/" in model and (model_prefixed or model.split("/", 1)[0] == provider):
                        model = f"{active}/{model.split('/', 1)[1]}"
                    provider = active
                elif token:
                    provider = active

    if not token:
        raise KeyError(f"no access token found for provider '{provider}' in auth.json")

    # Security (no regress): the resolved endpoint must always use TLS before
    # we attach the bearer token and send memory to it. The only HTTP exception
    # is a loopback endpoint (localhost / 127.0.0.1 / ::1), which is how local
    # providers such as LLM Studio/Ollama are served. A remote host reached in
    # cleartext is refused — sending a live credential + the agent's memory to
    # an unvalidated or plaintext host is exactly the exfiltration this guard
    # exists to prevent.
    _validate_https_endpoint(base_url)

    return {"provider": provider, "base_url": base_url, "model": model, "token": token}


def _validate_https_endpoint(base_url: str) -> None:
    """Require https:// on the resolved endpoint; allow http:// only for loopback.

    Raises KeyError so load_config's callers (and main -> exit 2) treat a bad
    endpoint as an error, never as "contradictions found".
    """
    try:
        from urllib.parse import urlparse
        parts = urlparse(base_url)
    except Exception as e:  # unparseable URL
        raise KeyError(
            f"invalid model.base_url {base_url!r}: cannot parse it ({type(e).__name__}). "
            f"Refusing to send credentials to an unvalidated endpoint."
        )
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if scheme == "https":
        return
    if scheme == "http" and host in ("localhost", "127.0.0.1", "::1"):
        return
    raise KeyError(
        f"model.base_url {base_url!r} is not https (and not a loopback http "
        f"endpoint) — refusing to send the bearer token and memory to a "
        f"cleartext/foreign host. Use https://, or a loopback base_url for a "
        f"local provider."
    )


def collect_memory(hermes_home: Path) -> str:
    mem_dir = hermes_home / "memories"
    parts = []
    for idx in ("MEMORY.md", "USER.md"):
        p = mem_dir / idx
        if p.exists():
            parts.append(f"### {idx}\n{p.read_text(encoding='utf-8')}")
    ext = mem_dir / "extended"
    if ext.is_dir():
        for f in sorted(ext.glob("*.md")):
            if f.name == "README.md":
                continue
            parts.append(f"### extended/{f.name}\n{f.read_text(encoding='utf-8')}")
    if not parts:
        raise FileNotFoundError(f"no memory found in {mem_dir}")
    return "\n\n".join(parts)


def chunk_memory(memory: str) -> list:
    """Split memory into overlapping chunks to stay under server timeouts."""
    if len(memory) <= CHUNK_SIZE:
        return [memory]
    chunks = []
    start = 0
    while start < len(memory):
        end = min(start + CHUNK_SIZE, len(memory))
        if end < len(memory):
            nl = memory.rfind(chr(10), start + CHUNK_OVERLAP, end)
            if nl != -1:
                end = nl + 1
        chunks.append(memory[start:end])
        if end >= len(memory):
            break
        start = max(start, end - CHUNK_OVERLAP)
    return chunks


def parse_api_response(raw: str) -> dict:
    """Parse the raw HTTP body. Raises JSONDecodeError on non-JSON so the
    caller can retry (server latency bodies are often plain text)."""
    return json.loads(raw)


def extract_reply_content(resp) -> str:
    """Return choices[0].message.content as a string, or raise ValueError.

    An HTTP 200 with an unexpected JSON shape (an error object, missing
    choices/message, a null content, ...) is a retryable server problem,
    not a crash: the caller treats ValueError like a non-JSON body.
    """
    if not isinstance(resp, dict):
        raise ValueError(f"response is {type(resp).__name__}, expected a JSON object")
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("response has no choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise ValueError("choices[0].message is missing or not an object")
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError(f"choices[0].message.content is {type(content).__name__}")
    return content


def extract_json_array(text: str):
    """Best-effort parse of a chatty LLM reply into a JSON list.
    Tries: direct load, fenced ``` block, then every [..] span
    (longest first). Returns None when no valid array is found."""
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        parts = t.split("```")
        if len(parts) >= 2:
            t = parts[1]
            if t.startswith("json"):
                t = t[4:]
            t = t.strip()
    try:
        v = json.loads(t)
        if isinstance(v, list):
            return v
    except (json.JSONDecodeError, ValueError):
        pass
    starts = [i for i, c in enumerate(t) if c == "["]
    ends = [i for i, c in enumerate(t) if c == "]"]
    for s in starts:
        for e in reversed(ends):
            if e <= s:
                break
            try:
                v = json.loads(t[s:e + 1])
                if isinstance(v, list):
                    return v
            except (json.JSONDecodeError, ValueError):
                continue
    return None


def call_llm_once(cfg: dict, prompt: str) -> list:
    body = json.dumps({
        "model": cfg["model"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8000,
        "temperature": 0.1,
    }).encode("utf-8")
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url, data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['token']}",
            "User-Agent": UA,
        },
    )
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                raw = r.read().decode("utf-8", errors="replace")
            try:
                resp = parse_api_response(raw)
                content = extract_reply_content(resp)
            except (json.JSONDecodeError, ValueError) as e:
                print(f"  [retry {attempt}/{MAX_RETRIES}] unusable response ({type(e).__name__}: {e}) — waiting {RETRY_BASE_DELAY * attempt}s...")
                time.sleep(RETRY_BASE_DELAY * attempt)
                continue
            found = extract_json_array(content)
            if found is not None:
                return found
            print(f"  [retry {attempt}/{MAX_RETRIES}] non-JSON LLM reply — waiting {RETRY_BASE_DELAY * attempt}s...")
            print("    excerpt:", repr(content[:200]), file=sys.stderr)
            time.sleep(RETRY_BASE_DELAY * attempt)
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode("utf-8", errors="replace")[:200]
            except (OSError, http.client.HTTPException):
                detail = ""
            last_err = f"HTTP {e.code}: {detail}"
            if e.code == 429 or e.code >= 500:  # 500/502/503/504/520/524 + rate-limit
                print(f"  [retry {attempt}/{MAX_RETRIES}] {e.code} (server latency) — waiting {RETRY_BASE_DELAY * attempt}s...")
                time.sleep(RETRY_BASE_DELAY * attempt)
                continue
            print(f"ERROR API {last_err}", file=sys.stderr)
            sys.exit(2)
        except (TimeoutError, urllib.error.URLError, http.client.HTTPException, OSError) as e:
            last_err = f"{type(e).__name__}: {e}"
            print(f"  [retry {attempt}/{MAX_RETRIES}] transport error ({type(e).__name__}) — waiting {RETRY_BASE_DELAY * attempt}s...")
            time.sleep(RETRY_BASE_DELAY * attempt)
    print(f"ERROR: failed after {MAX_RETRIES} attempts ({last_err})", file=sys.stderr)
    sys.exit(2)
def call_llm(cfg: dict, memory: str, dry_run: bool = False) -> list:
    if dry_run:
        print("[dry-run] no API call — memory collected:", len(memory), "chars")
        return []
    chunks = chunk_memory(memory)
    print(f"[pass LLM] {len(chunks)} chunk(s) — {len(memory)} chars")
    all_found = []
    for i, chunk in enumerate(chunks, 1):
        print(f"[pass LLM] chunk {i}/{len(chunks)} ({len(chunk)} chars)...")
        prompt = PROMPT_TEMPLATE.format(memory=chunk)
        found = call_llm_once(cfg, prompt)
        all_found.extend(found)
    seen = set()
    dedup = []
    for c in all_found:
        if not isinstance(c, dict):
            continue
        fa = c.get("fait_a") if isinstance(c.get("fait_a"), str) else ""
        fb = c.get("fait_b") if isinstance(c.get("fait_b"), str) else ""
        key = (fa[:60], fb[:60])
        if key not in seen:
            seen.add(key)
            dedup.append(c)
    return dedup


def write_report(out_path: Path, text: str) -> None:
    """Write the report through a unique, O_EXCL temp file in the same directory.

    mkstemp never follows a pre-existing symlink at the temp path, and the temp
    file is removed if the write or the rename fails.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=out_path.name + ".", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_name, out_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main() -> int:
    """Exit 0 = no contradiction, 1 = contradictions found, 2 = any error."""
    try:
        return _run()
    except Exception as e:
        # Unexpected errors must never exit 1: that code means "contradictions found".
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


def _run() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("hermes_home", nargs="?", default=os.environ.get("HERMES_HOME", ""))
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    hermes_home = Path(args.hermes_home) if args.hermes_home else Path.home() / ".hermes"
    out_path = Path(args.out) if args.out else hermes_home / "memories" / "contradictions-report.md"

    memory = collect_memory(hermes_home)
    if args.dry_run:
        cfg = {"model": "dry-run", "base_url": "", "token": ""}
    else:
        try:
            cfg = load_config(hermes_home)
        except KeyError as e:
            print(f"ERROR: {e.args[0] if e.args else e}", file=sys.stderr)
            return 2
    contradictions = call_llm(cfg, memory, args.dry_run)

    if contradictions:
        lines = [
            "# Memory contradiction report",
            "",
            f"_Generated {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')} — model {cfg['model']}_",
            "",
            f"**{len(contradictions)} contradiction(s) detected.** Resolve manually:",
            "",
        ]
        for i, c in enumerate(contradictions, 1):
            lines += [
                f"## {i}. {c.get('raison', 'Contradiction')}",
                "",
                f"- **Fact A:** {c.get('fait_a', '?')}",
                f"  - Source: {c.get('source_a', '?')}",
                f"- **Fact B:** {c.get('fait_b', '?')}",
                f"  - Source: {c.get('source_b', '?')}",
                "",
            ]
        write_report(out_path, "\n".join(lines))
        print(f"FOUND: {len(contradictions)} contradiction(s) -> {out_path}")
        return 1
    else:
        write_report(
            out_path,
            "# Memory contradiction report\n\n"
            f"_Generated {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')} — model {cfg['model']}_\n\n"
            "OK: no contradiction detected.\n",
        )
        print(f"OK: no contradiction -> {out_path}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
