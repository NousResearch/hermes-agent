/**
 * Browser-hosted (Webapp) MCP OAuth sign-in, end to end with a real gateway, real OAuth MCP mock,
 * and real Chromium on a non-loopback origin (127.0.0.2).
 *
 * Proves HADESK-142 end to end:
 *  - clicking Authenticate in the server's Connections sheet hits POST /api/mcp/servers/{name}/auth;
 *  - the gateway registers and emits redirect_uri = <serving origin>/api/mcp/oauth/callback/<name>
 *    (never a backend 127.0.0.1 loopback listener);
 *  - Chromium opens the provider tab synchronously, follows the redirect back to the gateway's
 *    public callback route, completes the PKCE token exchange, persists OAuth tokens in HERMES_HOME,
 *    and polls GET /api/mcp/oauth/flows/{id} to approved with discovered tools.
 *
 * Linux (127.0.0.0/8 alias); needs the Webapp renderer (`pnpm run build:webapp`) and Chromium.
 */
import { spawnSync } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import * as fs from 'node:fs'
import * as http from 'node:http'
import { connect, createServer, type Server as NetServer } from 'node:net'
import * as path from 'node:path'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'

import {
  composer,
  coreAppEnv,
  type CoreSandbox,
  createCoreSandbox,
  DESKTOP_ROOT,
  REPO_ROOT,
  sandboxProcesses,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

const PYTHON = process.env.HERMES_E2E_PYTHON || 'python3'

interface MockOAuthMcp {
  authorizedRedirects: string[]
  close: () => Promise<void>
  mcpUrl: string
  registeredRedirects: string[]
}

function freePort(host: string): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = createServer()

    server.once('error', reject)
    server.listen(0, host, () => {
      const address = server.address()

      server.close(() => resolve(typeof address === 'object' && address ? address.port : 0))
    })
  })
}

function forward(host: string, port: number): Promise<NetServer> {
  const server = createServer(client => {
    const upstream = connect(port, '127.0.0.1')

    client.pipe(upstream).pipe(client)
    client.on('error', () => upstream.destroy())
    upstream.on('error', () => client.destroy())
  })

  return new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(port, host, () => resolve(server))
  })
}

function readBody(req: http.IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = []

    req.on('data', chunk => chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)))
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')))
    req.on('error', reject)
  })
}

function sendJson(res: http.ServerResponse, status: number, body: unknown, headers?: Record<string, string>): void {
  res.writeHead(status, { 'Content-Type': 'application/json', ...headers })
  res.end(JSON.stringify(body))
}

async function handleOAuthRegister(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  registeredRedirects: string[]
): Promise<void> {
  const payload = JSON.parse((await readBody(req)) || '{}') as { redirect_uris?: string[] }
  const redirectUris = Array.isArray(payload.redirect_uris) ? payload.redirect_uris : []

  registeredRedirects.push(...redirectUris)
  sendJson(res, 201, {
    client_id: 'e2e-mcp-client',
    client_id_issued_at: Math.floor(Date.now() / 1000),
    grant_types: ['authorization_code', 'refresh_token'],
    redirect_uris: redirectUris,
    response_types: ['code'],
    token_endpoint_auth_method: 'none'
  })
}

function handleOAuthAuthorize(url: URL, res: http.ServerResponse, base: string, authorizedRedirects: string[]): void {
  const redirectUri = url.searchParams.get('redirect_uri') || ''
  const state = url.searchParams.get('state') || ''

  authorizedRedirects.push(redirectUri)
  const target = new URL(redirectUri)

  target.searchParams.set('code', 'e2e-auth-code')
  target.searchParams.set('state', state)
  target.searchParams.set('iss', base)
  res.writeHead(302, { Location: target.toString() })
  res.end()
}

async function handleOAuthToken(req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
  const form = new URLSearchParams(await readBody(req))

  if (form.get('code') !== 'e2e-auth-code') {
    sendJson(res, 400, { error: 'invalid_grant' })

    return
  }

  sendJson(res, 200, {
    access_token: 'e2e-mcp-access-token',
    expires_in: 3600,
    token_type: 'Bearer'
  })
}

async function handleMcpEndpoint(req: http.IncomingMessage, res: http.ServerResponse, base: string): Promise<void> {
  if (req.headers.authorization !== 'Bearer e2e-mcp-access-token') {
    res.writeHead(401, {
      'WWW-Authenticate': `Bearer resource_metadata="${base}/.well-known/oauth-protected-resource"`
    })
    res.end('unauthorized')

    return
  }

  if (req.method === 'DELETE' || req.method === 'GET') {
    res.writeHead(req.method === 'DELETE' ? 200 : 405)
    res.end()

    return
  }

  const rpc = JSON.parse((await readBody(req)) || '{}') as { id?: unknown; method?: string }

  if (rpc.method === 'notifications/initialized') {
    res.writeHead(202, { 'Mcp-Session-Id': 'e2e-mcp-session' })
    res.end()

    return
  }

  const rpcResults: Record<string, unknown> = {
    initialize: {
      capabilities: { tools: {} },
      protocolVersion: '2025-03-26',
      serverInfo: { name: 'e2e-oauth-mcp', version: '1.0.0' }
    },
    'tools/list': {
      tools: [
        {
          description: 'Ping E2E OAuth MCP server',
          inputSchema: { properties: {}, type: 'object' },
          name: 'ping_reports'
        }
      ]
    }
  }

  sendJson(
    res,
    200,
    { id: rpc.id, jsonrpc: '2.0', result: rpcResults[rpc.method ?? ''] ?? {} },
    { 'Mcp-Session-Id': 'e2e-mcp-session' }
  )
}

/** Minimal RFC 9728 + RFC 8414 + RFC 7591 + Streamable HTTP MCP server for real OAuth E2E. */
async function startMockOAuthMcp(): Promise<MockOAuthMcp> {
  const registeredRedirects: string[] = []
  const authorizedRedirects: string[] = []
  let base = ''

  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url || '/', base)
    const { pathname } = url

    if (req.method === 'GET' && pathname.startsWith('/.well-known/oauth-protected-resource')) {
      sendJson(res, 200, { authorization_servers: [base], resource: `${base}/mcp` })

      return
    }

    if (req.method === 'GET' && pathname.startsWith('/.well-known/oauth-authorization-server')) {
      sendJson(res, 200, {
        authorization_endpoint: `${base}/authorize`,
        code_challenge_methods_supported: ['S256'],
        grant_types_supported: ['authorization_code', 'refresh_token'],
        issuer: base,
        registration_endpoint: `${base}/register`,
        response_types_supported: ['code'],
        token_endpoint: `${base}/token`
      })

      return
    }

    if (req.method === 'POST' && pathname === '/register') {
      await handleOAuthRegister(req, res, registeredRedirects)

      return
    }

    if (req.method === 'GET' && pathname === '/authorize') {
      handleOAuthAuthorize(url, res, base, authorizedRedirects)

      return
    }

    if (req.method === 'POST' && pathname === '/token') {
      await handleOAuthToken(req, res)

      return
    }

    if (pathname === '/mcp') {
      await handleMcpEndpoint(req, res, base)

      return
    }

    res.writeHead(404)
    res.end('not found')
  })

  await new Promise<void>((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', () => resolve())
  })

  const address = server.address()
  const port = typeof address === 'object' && address ? address.port : 0

  base = `http://127.0.0.1:${port}`

  return {
    authorizedRedirects,
    close: () => new Promise(resolve => server.close(() => resolve())),
    mcpUrl: `${base}/mcp`,
    registeredRedirects
  }
}

function runPython(sandbox: CoreSandbox, args: string[]): { code: number | null; output: string } {
  const result = spawnSync(PYTHON, args, {
    cwd: REPO_ROOT,
    env: coreAppEnv(sandbox),
    encoding: 'utf8',
    timeout: 180_000
  })

  return { code: result.status, output: `${result.stdout ?? ''}${result.stderr ?? ''}` }
}

function pythonValue(sandbox: CoreSandbox, code: string, ...args: string[]): string {
  const result = runPython(sandbox, ['-c', code, ...args])

  expect(result.code, result.output).toBe(0)

  return result.output.trim()
}

async function signIn(page: Page, origin: string, password: string): Promise<void> {
  const response = await page.request.post(`${origin}/auth/password-login`, {
    data: { password, provider: 'basic', username: 'owner' },
    headers: { Origin: origin }
  })

  expect(response.status(), await response.text()).toBe(200)
}

test('Webapp MCP OAuth completes through the serving gateway public callback on a non-loopback origin', async () => {
  test.skip(process.platform !== 'linux', 'uses 127.0.0.2 non-loopback alias')
  expect(
    fs.existsSync(path.join(DESKTOP_ROOT, 'dist-webapp', 'index.html')),
    'the Webapp renderer is built (pnpm run build:webapp)'
  ).toBe(true)

  const model = await startScriptedProvider()
  const mcp = await startMockOAuthMcp()
  const sandbox = createCoreSandbox('webapp-mcp-oauth')
  const password = `throwaway-${randomBytes(9).toString('hex')}`
  let forwarder: NetServer | null = null
  let browser: Browser | null = null

  try {
    writeProviderHome(sandbox.hermesHome, model.url)
    const port = await freePort('127.0.0.1')
    const origin = `http://127.0.0.2:${port}`
    const hash = pythonValue(
      sandbox,
      'import sys; from plugins.dashboard_auth.basic import hash_password; print(hash_password(sys.argv[1]))',
      password
    )
    const secret = pythonValue(sandbox, 'import secrets; print(secrets.token_hex(32))')

    fs.appendFileSync(
      path.join(sandbox.hermesHome, 'config.yaml'),
      `\nwebapp:\n  enabled: true\n  port: ${port}\n  public_url: ${origin}\n` +
        `dashboard:\n  basic_auth:\n    username: owner\n    password_hash: '${hash}'\n    secret: '${secret}'\n` +
        `mcp_servers:\n  reports:\n    url: ${mcp.mcpUrl}\n    auth: oauth\n`
    )

    const started = runPython(sandbox, ['-m', 'hermes_cli.main', 'webapp', '--no-open', '--skip-build'])

    expect(started.code, started.output).toBe(0)
    forwarder = await forward('127.0.0.2', port)

    browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
    const context = await browser.newContext({ viewport: { height: 860, width: 1280 } })
    const page = await context.newPage()

    let authPostStatus = 0
    let approvedFlowSeen = false
    let approvedTools: string[] = []

    page.on('response', async response => {
      const url = response.url()

      if (url.includes('/api/mcp/servers/reports/auth') && response.request().method() === 'POST') {
        authPostStatus = response.status()
      }

      if (url.includes('/api/mcp/oauth/flows/') && response.request().method() === 'GET' && response.status() === 200) {
        try {
          const payload = (await response.json()) as { status?: string; tools?: { name: string }[] }

          if (payload.status === 'approved') {
            approvedFlowSeen = true
            approvedTools = (payload.tools ?? []).map(tool => tool.name)
          }
        } catch {
          // Ignore non-JSON/aborted polls.
        }
      }
    })

    await signIn(page, origin, password)
    await page.goto(`${origin}/`)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    // Deep-link directly to the Connectors page with the reports MCP server sheet open.
    await page.goto(`${origin}/#/capabilities?tab=connectors&server=reports`)

    // Click Authenticate inside that sheet. An unscoped button query also matches the onboarding
    // notice's "Sign in", which renders before the deep-linked sheet opens and starts no MCP flow.
    const sheet = page.locator('[data-slot="connection-sheet"]')
    const authButton = sheet.getByRole('button', { name: 'Authenticate', exact: true })

    await expect(authButton).toBeVisible({ timeout: 60_000 })

    const popupPromise = context.waitForEvent('page', { timeout: 60_000 })

    await authButton.click()
    const popup = await popupPromise

    await popup.waitForLoadState('domcontentloaded', { timeout: 60_000 })
    await expect(popup.locator('body')).toContainText(/Authorization received/i, { timeout: 60_000 })
    expect(popup.url()).toContain(`${origin}/api/mcp/oauth/callback/reports`)

    await expect.poll(() => approvedFlowSeen, { timeout: 60_000 }).toBe(true)
    expect(authPostStatus).toBe(200)
    expect(approvedTools).toContain('ping_reports')

    const expectedCallback = `${origin}/api/mcp/oauth/callback/reports`

    expect(mcp.registeredRedirects).toContain(expectedCallback)
    expect(mcp.authorizedRedirects).toEqual([expectedCallback])

    // Verify OAuth token state was persisted in the sandbox HERMES_HOME and the Connections sheet updates to Connected.
    const oauthDir = path.join(sandbox.hermesHome, 'mcp-tokens')

    expect(fs.existsSync(oauthDir) && fs.readdirSync(oauthDir).length > 0).toBe(true)
    await expect(sheet).toContainText(/Connected/i, { timeout: 30_000 })
    await expect(sheet).toContainText(/Review all 1|1 tools/i, { timeout: 30_000 })

    await popup.close()
  } finally {
    await browser?.close()
    forwarder?.close()
    await mcp.close()
    await model.close()

    for (const proc of sandboxProcesses(sandbox)) {
      try {
        process.kill(proc.pid, 'SIGTERM')
      } catch {
        // Already exited.
      }
    }

    sandbox.cleanup()
  }
})
