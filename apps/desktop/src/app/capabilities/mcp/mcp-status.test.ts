import { describe, expect, it } from 'vitest'

import { canAuthenticate, statusOf } from './mcp-status'

// Verbatim probe errors from POST /api/mcp/servers/NAME/test against a server that never
// answers and one that answers 401.
const TIMEOUT =
  "Connecting to MCP server 'slow' timed out after 30s (bounded by connect_timeout; an OAuth login also by oauth.timeout)"

const DENIED =
  'MCP server \'denied\': both Streamable HTTP and SSE transports failed (Streamable HTTP: Server returned an error response (HTTP 401 from POST http://127.0.0.1:38709/mcp: {"error":"unauthorized"}); SSE: Client error \'401 Unauthorized\''

const failed = (error: string) => ({ ok: false, error, tools: [] })

describe('statusOf', () => {
  it('reads a connect timeout as an error, not a sign-in, while a 401 still needs auth', () => {
    const server = { url: 'https://example.invalid/sse', headers: { Authorization: '${EXAMPLE_TOKEN}' } }

    expect(statusOf(server, failed(TIMEOUT))).toBe('error')
    expect(statusOf(server, failed(DENIED))).toBe('needs-auth')
    expect(statusOf(server, failed("Connection closed\nThe server wrote:\n  Cannot find module 'oauth'"))).toBe('error')
  })

  it('preserves disabled, pending, unknown, and successful statuses', () => {
    expect(statusOf({ enabled: false }, failed(DENIED))).toBe('off')
    expect(statusOf({}, 'probing')).toBe('probing')
    expect(statusOf({}, undefined)).toBe('unknown')
    expect(statusOf({}, { ok: true, tools: [] })).toBe('ok')
  })
})

describe('canAuthenticate', () => {
  it('offers sign-in for an auth: oauth entry that also sends static headers', () => {
    const url = 'https://gateway.example.com/mcps/example'
    const headers = { 'X-APP-KEY': '${APP_KEY}' }

    expect(canAuthenticate({ url, auth: 'oauth', headers }, 'needs-auth')).toBe(true)
    expect(canAuthenticate({ url, headers }, 'needs-auth')).toBe(false)
  })
})
