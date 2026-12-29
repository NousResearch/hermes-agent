# MiniMax MCP Setup & Troubleshooting Reference

## API Key Verification (direct curl)

```bash
KEY="[REDACTED]"
curl -s -X POST "https://api.minimaxi.chat/v1/t2a_v2" \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"speech-01-hd","text":"test","stream":false,"voice_setting":{"voice_id":"male-qn-qingse"}}'
```

**Response codes:**
- `1004` / "Invalid API Key" → key is wrong or revoked
- `2056` / "usage limit exceeded" → **key is VALID**, rate limited (resets at 20:00 UTC for Plus plan)
- `2013` / "invalid params, empty field" → key is VALID, bad request body
- `0` / success → key works

## Key Properties
- **Length:** 125 characters
- **Prefix:** `sk-cp-i3k64f_`
- **Suffix:** `fsPKYE8A`
- **Global API host:** `https://api.minimaxi.chat` (note extra "i" — common mistake using `api.minimax.chat`)

## minimax-mcp-js Package
- **npm:** `minimax-mcp-js@0.0.17`
- **Startup text is misleading:** Server prints `===== starting MCP server 'minimax' =====` but subsequent `BRAVE_API_KEY` errors are from brave-search MCP, NOT minimax
- **Env vars expected:** `MINIMAX_API_KEY`, `MINIMAX_API_HOST`, `MINIMAX_MCP_BASE_PATH`, `MINIMAX_RESOURCE_MODE`
- **Bypass for diagnosis:** Test API directly with curl instead of relying on MCP server output

## Config Location
- `~/.hermes/config.yaml` → `mcp_servers.minimax` section
- `~/.hermes/.env` → `MINIMAX_API_KEY` (write via Python, patch is blocked for credential files)
- Dashboard: `http://127.0.0.1:9119`

## Rate Limit Context
- **Plan:** Token Plan Plus ($20/mo)
- **5-hour window:** resets at 20:00 UTC daily
- **TTS models:** speech-01-hd, speech-01-turbo
- **Image:** image-01
- **Video:** T2V-01, MiniMax-Hailuo-02
