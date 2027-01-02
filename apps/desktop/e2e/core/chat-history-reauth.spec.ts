import * as fs from 'node:fs'
import * as http from 'node:http'
import { createRequire } from 'node:module'
import type { AddressInfo } from 'node:net'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { CLASSIC_SHELL, DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { coreAppEnv, createCoreSandbox, launchCoreApp } from './harness'

interface FixtureSocket {
  send: (data: string) => void
  on: (event: 'message', listener: (raw: unknown) => void) => void
  terminate: () => void
}

const { WebSocketServer } = createRequire(import.meta.url)('ws') as {
  WebSocketServer: new (options: { server: http.Server }) => {
    clients: Set<FixtureSocket>
    on: (event: 'connection', listener: (ws: FixtureSocket) => void) => void
    close: () => void
  }
}

// The socket survives a lost HTTP session cookie. The first history read is
// denied, hidden SSO lands on the login chooser, and only the user's login can
// restore the cookie. Exercise real Electron IPC and an actual login window.
for (const [locale, signInLabel] of [
  ['en', 'Sign in again'],
  ['de', 'Erneut anmelden']
]) {
  test(`a chat history 401 offers sign-in and reloads the same chat (${locale})`, async () => {
    const sandbox = createCoreSandbox('history-reauth')
    seedUiPreferences(sandbox.hermesHome, { ...CLASSIC_SHELL, ...DISCOVERY_SPLASHES_SEEN })
    const sessionId = 'history-reauth-session'
    const title = 'History sign-in fixture'
    const answer = 'The protected history has returned.'
    const row = {
      id: sessionId,
      title,
      source: 'desktop',
      profile: 'default',
      message_count: 2,
      started_at: Date.now() / 1000,
      last_active: Date.now() / 1000,
      model: 'fake-model',
      input_tokens: 1,
      output_tokens: 1,
      tool_call_count: 0
    }
    const messages = [
      { id: 1, row_id: 1, role: 'user', content: 'Remember this chat', timestamp: 1 },
      { id: 2, row_id: 2, role: 'assistant', content: answer, timestamp: 2 }
    ]
    let declinedReads = 0
    let restoredReads = 0
    let silentLogins = 0
    let manualLogins = 0
    const server = http.createServer((req, res) => {
      req.resume()
      const url = new URL(req.url ?? '/', 'http://localhost')
      const json = (body: unknown, status = 200) => {
        res.writeHead(status, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify(body))
      }

      switch (url.pathname) {
        case '/':
          silentLogins += 1
          res.writeHead(302, { Location: '/login?silent=1' })
          return res.end()
        case '/login':
          if (!url.searchParams.has('silent')) {
            manualLogins += 1
            res.setHeader('Set-Cookie', 'hermes_session_at=fixture-session; Path=/; HttpOnly; SameSite=Lax')
          }
          res.setHeader('Content-Type', 'text/html')
          return res.end('<html><body>Fixture sign-in</body></html>')
        case '/api/status':
          return json({ auth_required: true, auth_flows: [], version: '1.0.6', install_id: 'history-fixture' })
        case '/api/auth/providers':
          return json({ providers: [{ name: 'basic', supports_password: true }] })
        case '/api/auth/ws-ticket':
          return json({ ticket: 'fixture-ticket' })
        case '/api/health':
          return json({ ok: true, status: 'ok', version: '1.0.6' })
        case '/api/profiles':
          return json({ profiles: [{ name: 'default', is_default: true, active: true }], active: 'default' })
        case '/api/profiles/active':
          return json({ name: 'default', profile: 'default' })
        case '/api/config':
          return json({ display: { language: locale } })
        case '/api/sessions':
        case '/api/profiles/sessions':
          return json({ sessions: [row], total: 1 })
        case '/api/profiles/sessions/sidebar':
          return json({ recents: { sessions: [row] }, cron: { sessions: [] }, messaging: { sessions: [] } })
        case `/api/sessions/${sessionId}`:
          return json(row)
        case `/api/sessions/${sessionId}/messages`:
          if (!req.headers.cookie?.includes('hermes_session_at=fixture-session')) {
            declinedReads += 1
            return json(
              { error: 'unauthenticated', reason: 'no_cookie', detail: 'Unauthorized', login_url: '/login' },
              401
            )
          }
          restoredReads += 1
          return json({ session_id: sessionId, profile: 'default', messages })
        default:
          return url.pathname.startsWith('/api/config') ? json({}) : json({ error: 'not_found' }, 404)
      }
    })

    const wss = new WebSocketServer({ server })
    wss.on('connection', socket => {
      socket.send(
        JSON.stringify({
          jsonrpc: '2.0',
          method: 'event',
          params: {
            type: 'gateway.ready',
            payload: { change_events: true, heartbeat: false, replay_epoch: 'history-reauth' }
          }
        })
      )
      socket.on('message', raw => {
        const request = JSON.parse(String(raw))
        if (request.id === undefined) {
          return
        }

        const results: Record<string, unknown> = {
          'setup.status': { provider_configured: true, ready: true },
          'setup.runtime_check': { ok: true, provider: 'fake', model: 'fake-model' },
          'onboarding.state': { active: false, completed: true },
          'process.list': { processes: [] },
          'session.control.read': { control: { goal: null, loop: null, heartbeat: null, revision: '', updated_at: 0 } },
          'session.list': { sessions: [row], total: 1 },
          'session.resume': {
            session_id: 'history-runtime',
            resumed: sessionId,
            session_key: sessionId,
            info: { desktop_protocol: 'hermes-gateway-v1', provider: 'fake', model: 'fake-model' },
            messages: [],
            messages_omitted: true,
            message_count: 2,
            running: false
          }
        }
        socket.send(JSON.stringify({ jsonrpc: '2.0', id: request.id, result: results[request.method] ?? {} }))
      })
    })
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
    const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`
    fs.writeFileSync(
      path.join(sandbox.userDataDir, 'connections.json'),
      JSON.stringify({
        version: 2,
        primary: 'history-gateway',
        launchMode: 'primary',
        lastUsed: 'history-gateway',
        connections: [{ id: 'history-gateway', kind: 'remote', label: 'History gateway', authMode: 'oauth', url }]
      })
    )

    let app: Awaited<ReturnType<typeof launchCoreApp>>['app'] | undefined
    try {
      const launched = await launchCoreApp(coreAppEnv(sandbox, { HERMES_DESKTOP_DEV_SERVER: '' }))
      app = launched.app
      const page = launched.page
      await page.getByText(title, { exact: true }).first().click({ timeout: 60_000 })
      const signIn = page.getByRole('button', { name: signInLabel, exact: true })
      await expect(signIn).toBeVisible({ timeout: 30_000 })
      expect(declinedReads).toBeGreaterThan(0)
      expect(silentLogins).toBeGreaterThan(0)
      expect(manualLogins).toBe(0)
      await page.screenshot({ path: test.info().outputPath('history-sign-in-required.png') })

      await signIn.click()
      await expect.poll(() => manualLogins).toBe(1)
      await expect(page.getByText(answer, { exact: true })).toBeVisible({ timeout: 30_000 })
      await expect(signIn).toHaveCount(0)
      expect(restoredReads).toBeGreaterThan(0)
      await page.screenshot({ path: test.info().outputPath('history-sign-in-restored.png') })
    } finally {
      await app?.close()
      for (const client of wss.clients) {
        client.terminate()
      }
      wss.close()
      server.closeAllConnections()
      await new Promise<void>(resolve => server.close(() => resolve()))
      sandbox.cleanup()
    }
  })
}
