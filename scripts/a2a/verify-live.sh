#!/usr/bin/env bash
# verify-live.sh — post-restart verification for an A2A delegation deploy.
#
# READ-ONLY: this script never restarts, stops or reconfigures anything. It only probes the
# already-running gateway. Run it AFTER the gateway has been restarted onto the merged code.
#
# Exit code: 0 on PASS, 1 on any failure. The peer token is read from a file and never
# printed (it goes into a mode-600 curl config file and an env var, never into argv or logs).
#
# Every path and endpoint is configurable, so the same script works on a host, in a checkout
# and against a container-reachable URL:
#
#   HERMES_HOME      Hermes home                              (default: ~/.hermes)
#   A2A_URL          endpoint to verify                       (default: http://127.0.0.1:${A2A_PORT:-9900})
#   A2A_TOKEN_FILE   file holding the peer bearer token       (default: $HERMES_HOME/a2a/mcp-local.token)
#   HERMES_REPO      checkout that holds hermes_delegate      (default: $HERMES_HOME/hermes-agent)
#   HERMES_PYTHON    interpreter with the 'mcp' extra         (default: $HERMES_REPO/venv/bin/python)
#   A2A_BIND_HOST    address the gateway should listen on     (default: the A2A_URL host)
#   A2A_AGENTS       space-separated agents to delegate to    (default: "default")
#
# Usage:
#   scripts/a2a/verify-live.sh
#   A2A_URL=http://hermes-a2a:8787 A2A_TOKEN_FILE=./hermes-a2a.token scripts/a2a/verify-live.sh
set -uo pipefail

HERMES_HOME=${HERMES_HOME:-$HOME/.hermes}
# Only an *explicitly set* A2A_PORT overrides the port the URL names (see PORT below).
A2A_PORT_ENV=${A2A_PORT:-}
A2A_PORT=${A2A_PORT:-9900}
URL=${A2A_URL:-http://127.0.0.1:$A2A_PORT}
URL=${URL%/}
TOKEN_FILE=${A2A_TOKEN_FILE:-$HERMES_HOME/a2a/mcp-local.token}
REPO=${HERMES_REPO:-$HERMES_HOME/hermes-agent}
PY=${HERMES_PYTHON:-$REPO/venv/bin/python}
AGENTS=${A2A_AGENTS:-default}

# Host:port the listener should answer on: explicit A2A_BIND_HOST wins, else the URL's host.
URL_AUTHORITY=${URL#*://}
URL_AUTHORITY=${URL_AUTHORITY%%/*}
URL_HOST=${URL_AUTHORITY%%:*}
if [ "$URL_AUTHORITY" = "$URL_HOST" ]; then URL_PORT=80; else URL_PORT=${URL_AUTHORITY##*:}; fi
HOST=${A2A_BIND_HOST:-$URL_HOST}
PORT=${A2A_PORT_ENV:-$URL_PORT}

CARD_URL="$URL/.well-known/agent-card.json"
FAILED=0

[ -x "$PY" ] || PY=python3

ok()   { printf '  OK   %s\n' "$*"; }
bad()  { printf '  FAIL %s\n' "$*"; FAILED=1; }
step() { printf '\n[%s] %s\n' "$1" "$2"; }

CFG=""
MCP_RC=0
MCP_LOG=""
cleanup() { [ -n "$CFG" ] && rm -f "$CFG"; [ -n "$MCP_LOG" ] && rm -f "$MCP_LOG"; }
trap cleanup EXIT

printf 'A2A live verification against %s\n' "$URL"
printf 'hermes home: %s\n' "$HERMES_HOME"
printf 'checkout:    %s\n' "$REPO"
printf 'token file:  %s (value never printed)\n' "$TOKEN_FILE"

TOKEN=""
if [ -s "$TOKEN_FILE" ]; then
  TOKEN=$(tr -d '\r\n' < "$TOKEN_FILE")
fi

# ---------------------------------------------------------------- (a) listener
step a "gateway listens on $HOST:$PORT"
LISTEN=$(ss -ltnH 2>/dev/null | awk '{print $4}' | grep -E "[:.]${PORT}\$" | sort -u || true)
if [ -z "$LISTEN" ]; then
  bad "nothing is listening on port $PORT (ss -ltn)"
else
  printf '  addrs: %s\n' "$(printf '%s' "$LISTEN" | tr '\n' ' ')"
  # A wildcard bind (0.0.0.0 / :: / *) covers every address, so it satisfies any expected host.
  if printf '%s\n' "$LISTEN" | grep -qE "^(\*|0\.0\.0\.0|\[::\]|::):${PORT}\$"; then
    ok "listening on a wildcard address (covers $HOST:$PORT)"
  elif printf '%s\n' "$LISTEN" | grep -qE "^\[?${HOST}\]?:${PORT}\$"; then
    ok "listening on $HOST:$PORT"
  else
    bad "port $PORT is listening but not on $HOST (expected A2A_HOST=$HOST)"
  fi
fi

# ------------------------------------------------------- (b) agent card (GET)
step b "GET $CARD_URL"
CARD=$(curl -fsS --max-time 15 "$CARD_URL" 2>/dev/null || true)
if [ -z "$CARD" ]; then
  bad "agent card is not served"
else
  NAME=$(printf '%s' "$CARD" | "$PY" -c 'import json,sys
try:
    print(json.load(sys.stdin).get("name",""))
except Exception:
    print("")' 2>/dev/null || true)
  if [ -n "$NAME" ]; then
    ok "agent card name: $NAME"
  else
    bad "agent card did not parse or has no name"
  fi
fi

# --------------------------------------------- (c) unauthenticated SendMessage
step c "POST SendMessage with no token (expect JSON-RPC error -32050)"
NOAUTH_BODY='{"jsonrpc":"2.0","id":1,"method":"SendMessage","params":{"message":{"role":"user","messageId":"verify-noauth","parts":[{"kind":"text","text":"ping"}]}}}'
RESP=$(curl -sS --max-time 20 -X POST "$URL/" -H 'Content-Type: application/json' -d "$NOAUTH_BODY" 2>/dev/null || true)
ERRCODE=$(printf '%s' "$RESP" | "$PY" -c 'import json,sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("")
    raise SystemExit
print(d.get("error", {}).get("code", ""))' 2>/dev/null || true)
if [ "$ERRCODE" = "-32050" ]; then
  ok "no-token request rejected with error code -32050"
else
  bad "no-token request did not return -32050 (got: ${ERRCODE:-<no JSON-RPC error>})"
  printf '  body: %s\n' "$(printf '%s' "$RESP" | head -c 400)"
fi

# ------------------------------------ (d) authenticated GET / served_agents
if [ -z "$TOKEN" ]; then
  step d "GET / with the peer token — SKIPPED (token file empty/missing)"
  bad "no token in $TOKEN_FILE"
else
  step d "GET / with the peer token (served_agents)"
  CFG=$(mktemp) && chmod 600 "$CFG"
  printf 'header = "Authorization: Bearer %s"\n' "$TOKEN" > "$CFG"
  ROOT=$(curl -sS --max-time 20 -K "$CFG" "$URL/" 2>/dev/null || true)
  SLUGS=$(printf '%s' "$ROOT" | "$PY" -c 'import json,sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("")
    raise SystemExit
agents = d.get("served_agents")
if agents is None:
    print("")
else:
    print(",".join(str(a.get("slug")) for a in agents))' 2>/dev/null || true)
  if [ -z "$SLUGS" ]; then
    bad "GET / returned no served_agents with the token (see body below)"
    printf '  body: %s\n' "$(printf '%s' "$ROOT" | head -c 400)"
  else
    ok "served_agents: $SLUGS"
    case ",$SLUGS," in
      *,default,*) ok "served_agents includes the gateway's own 'default' agent" ;;
      *) bad "served_agents has no 'default' slug" ;;
    esac
  fi
fi

# -------------------------------- (e)(f)(g) real MCP stdio session (SDK client)
if [ -z "$TOKEN" ]; then
  step efg "MCP stdio session — SKIPPED (no token)"
  bad "no token available for the MCP bridge"
else
  step efg "MCP stdio: list_tools, hermes_agents, hermes_delegate ($AGENTS), hermes_session_list"
  if [ ! -d "$REPO/hermes_delegate" ]; then
    bad "the checkout has no hermes_delegate package ($REPO) — set HERMES_REPO to the merge"
  fi
  # stderr is kept in a file on purpose: the failure text is what the hint below is derived
  # from, so a generic "it failed" can never be dressed up as a "not trusted" diagnosis.
  MCP_LOG=$(mktemp)
  A2A_VERIFY_URL="$URL" A2A_VERIFY_REPO="$REPO" A2A_VERIFY_AGENTS="$AGENTS" \
    HERMES_DELEGATE_TOKEN="$TOKEN" "$PY" - <<'PY' 2>"$MCP_LOG"
import asyncio
import json
import os
import sys

URL = os.environ["A2A_VERIFY_URL"]
REPO = os.environ["A2A_VERIFY_REPO"]
AGENTS = [a for a in os.environ.get("A2A_VERIFY_AGENTS", "default").split() if a]


def text_of(res):
    out = []
    for item in (getattr(res, "content", None) or []):
        text = getattr(item, "text", None)
        if text:
            out.append(text)
    return "\n".join(out)


def parse_json(text):
    try:
        return json.loads(text)
    except Exception:
        return None


async def main():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    failures = []
    env = dict(os.environ)
    env.setdefault("HERMES_QUIET", "1")

    # cwd=REPO: the venv's editable-install finder may predate hermes_delegate, so
    # `-m hermes_delegate` only resolves with the checkout on sys.path.
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hermes_delegate", "--url", URL],
        env=env,
        cwd=REPO,
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = sorted(t.name for t in (await session.list_tools()).tools)
            print("  tools: %s" % ", ".join(tools))
            for need in ("hermes_agents", "hermes_delegate", "hermes_session_list"):
                if need not in tools:
                    failures.append("tool missing: %s" % need)

            res = await session.call_tool("hermes_agents", {})
            agents_txt = text_of(res)
            print("  hermes_agents -> %s" % (agents_txt[:1200] or "<empty>"))
            agents = (parse_json(agents_txt) or {}).get("agents") or []
            slugs = [str(a.get("slug")) for a in agents]
            print("  agent slugs: %s" % (", ".join(slugs) or "<none>"))
            if getattr(res, "isError", False):
                failures.append("hermes_agents returned a tool error: %s" % (agents_txt[:300] or "<empty>"))

            for agent in AGENTS:
                res = await session.call_tool(
                    "hermes_delegate",
                    {
                        "agent": agent,
                        "task": "Reply with exactly: A2A-LIVE-OK",
                        "wait_seconds": 45,
                    },
                )
                txt = text_of(res)
                payload = parse_json(txt) or {}
                state = payload.get("state", "")
                result = str(payload.get("result", "") or "")
                print("  delegate[%s] state=%r" % (agent, state))
                print("  delegate[%s] result=%r" % (agent, result[:600]))
                if getattr(res, "isError", False):
                    failures.append("delegate[%s] tool error: %s" % (agent, txt[:300] or "<empty>"))
                elif state != "completed":
                    failures.append("delegate[%s] state=%r, expected 'completed'" % (agent, state))
                elif "A2A-LIVE-OK" not in result:
                    failures.append(
                        "delegate[%s] completed but its result does not contain A2A-LIVE-OK: %r"
                        % (agent, result[:200] or "<empty result>"))

            res = await session.call_tool("hermes_session_list", {})
            print("  hermes_session_list -> %s" % (text_of(res)[:1200] or "<empty>"))
            if getattr(res, "isError", False):
                failures.append("hermes_session_list returned a tool error: %s"
                                % (text_of(res)[:300] or "<empty>"))

    if failures:
        for failure in failures:
            print("  MCP-FAIL: %s" % failure, file=sys.stderr)
        return 1
    return 0


raise SystemExit(asyncio.run(main()))
PY
  MCP_RC=$?

  if [ "$MCP_RC" -eq 0 ]; then
    ok "MCP stdio session: agents listed, every delegate completed with A2A-LIVE-OK, sessions listed"
  else
    bad "MCP stdio session reported failures (exit $MCP_RC)"
    # Report what actually happened, in this order:
    #   1. a real A2A error code, if one is in the failure text (-32052 is the ONLY code that
    #      means "peer not in A2A_TRUSTED_PEERS", so only that one earns the trust hint);
    #   2. otherwise the failure lines themselves (an empty result, a bad state, a tool error).
    CODE=$(grep -oE -- '-3[0-9]{4}' "$MCP_LOG" 2>/dev/null | head -1 || true)
    DETAIL=$(grep -E 'MCP-FAIL|Error|error|Traceback|Exception' "$MCP_LOG" 2>/dev/null | head -3 || true)
    [ -n "$CODE" ] && printf '  error code: %s\n' "$CODE"
    if [ -n "$DETAIL" ]; then
      printf '  failure: %s\n' "$(printf '%s' "$DETAIL" | tr '\n' '|' | sed 's/|$//')"
    else
      printf '  failure: %s\n' "$(head -c 400 "$MCP_LOG" 2>/dev/null || printf '<no stderr>')"
    fi
    if [ "$CODE" = "-32052" ]; then
      printf '  hint: -32052 is "not trusted": the peer this token maps to is missing from the\n'
      printf '        gateway A2A_TRUSTED_PEERS (and the token must be in A2A_PEER_TOKENS).\n'
    elif [ -n "$CODE" ]; then
      printf '  hint: %s is not a trust refusal — read the failure line above and the gateway log.\n' "$CODE"
    else
      printf '  hint: no A2A error code in the failure — read the MCP-FAIL line above (a trust\n'
      printf '        refusal would carry -32052). If step [a] failed, the listener is not up at\n'
      printf '        all; otherwise the gateway answered and the agent turn produced nothing.\n'
    fi
  fi
fi

# ------------------------------------------------------------------- verdict
printf '\n'
if [ "$FAILED" -eq 0 ]; then
  printf 'PASS: A2A delegation is live on %s\n' "$URL"
  exit 0
fi
printf 'FAIL: A2A delegation verification failed (see FAIL lines above)\n'
exit 1
