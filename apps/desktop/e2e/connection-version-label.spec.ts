/**
 * The status bar's backend version label follows the ACTIVE connection, and the
 * client label stays this machine's own install whichever backend the window is on.
 *
 * Two loopback fake gateways registered in connections.json (v2): A is the
 * primary (reports 0.21.5), B is a second remote (reports 0.22.1, display
 * 0.22.1+72). The app boots on A, the user switches to B through the sidebar's
 * device popover, and the backend label must re-resolve to B's version instead of staying
 * on A's, while the client label never takes either remote's version.
 */

import * as fs from 'node:fs'
import * as http from 'node:http'
import { createRequire } from 'node:module'
import type { AddressInfo } from 'node:net'
import * as path from 'node:path'

import type { Page } from '@playwright/test'

import { buildAppEnv, createSandbox, launchDesktop } from './fixtures'
import { allowErrorBanners, expect, test } from './test'

interface FakeSocket {
  send: (data: string) => void
  on: (event: 'message', listener: (raw: unknown) => void) => void
  terminate: () => void
}

interface FakeSocketServer {
  clients: Set<FakeSocket>
  on: (event: 'connection', listener: (ws: FakeSocket) => void) => void
  close: () => void
}

// `ws` is a workspace dependency without bundled types; keep the surface we use typed here.
const { WebSocketServer } = createRequire(import.meta.url)('ws') as {
  WebSocketServer: new (options: { server: http.Server }) => FakeSocketServer
}

const outPath = (file: string): string =>
  process.env.HERMES_E2E_OUT ? path.join(process.env.HERMES_E2E_OUT, file) : test.info().outputPath(file)

interface FakeGateway {
  url: string
  hits: string[]
  close: () => Promise<void>
}

async function startFakeGateway(name: string, health: Record<string, unknown>): Promise<FakeGateway> {
  const hits: string[] = []

  const server = http.createServer((req, res) => {
    req.resume()
    const pathname = new URL(req.url ?? '/', 'http://x').pathname
    hits.push(`${req.method} ${req.url}`)
    res.setHeader('Content-Type', 'application/json')

    if (pathname === '/api/health') {
      return res.end(JSON.stringify(health))
    }

    if (pathname === '/api/status') {
      return res.end(JSON.stringify({ auth_required: false, version: health.version }))
    }

    if (pathname === '/api/profiles') {
      return res.end(
        JSON.stringify({ profiles: [{ name: 'default', is_default: true, active: true }], active: 'default' })
      )
    }

    if (pathname === '/api/profiles/active') {
      return res.end(JSON.stringify({ name: 'default', profile: 'default' }))
    }

    if (pathname.startsWith('/api/config')) {
      return res.end(JSON.stringify({}))
    }

    if (pathname === '/api/sessions') {
      return res.end(JSON.stringify({ sessions: [], total: 0 }))
    }

    res.statusCode = 404
    res.end(JSON.stringify({ error: 'not_found', gateway: name }))
  })

  const wss = new WebSocketServer({ server })
  wss.on('connection', ws => {
    hits.push('WS open')
    ws.send(
      JSON.stringify({
        jsonrpc: '2.0',
        method: 'event',
        params: { type: 'gateway.ready', payload: { change_events: true, heartbeat: false, replay_epoch: name } }
      })
    )
    ws.on('message', raw => {
      let msg: { id?: unknown; method?: string } = {}

      try {
        msg = JSON.parse(String(raw))
      } catch {
        return
      }

      if (msg.id !== undefined) {
        hits.push(`RPC ${msg.method}`)

        // A configured gateway, so no first-run onboarding overlay covers the rail.
        const result =
          msg.method === 'setup.status'
            ? { provider_configured: true, ready: true }
            : msg.method === 'setup.runtime_check'
              ? { ok: true, provider: 'fake', model: 'fake-model' }
              : msg.method === 'onboarding.state'
                ? { active: false, completed: true }
                : {}

        ws.send(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result }))
      }
    })
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))

  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    hits,
    close: async () => {
      for (const client of wss.clients) {
        client.terminate()
      }

      wss.close()
      server.closeAllConnections()
      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  }
}

const statusLabel = (page: Page, side: 'backend' | 'client') =>
  page.evaluate(prefix => {
    const match = document.body.innerText.match(new RegExp(`${prefix} v(\\S+)`))

    return match ? match[1] : null
  }, side)

test('backend version label follows a switch to another connection; the client label stays local', async () => {
  test.setTimeout(240_000)
  allowErrorBanners()
  const a = await startFakeGateway('A', { ok: true, status: 'ok', version: '0.21.5' })
  const b = await startFakeGateway('B', { ok: true, status: 'ok', version: '0.22.1', displayVersion: '0.22.1+72' })
  const sandbox = createSandbox('version-label')
  fs.writeFileSync(
    path.join(sandbox.userDataDir, 'connections.json'),
    JSON.stringify({
      version: 2,
      primary: 'gw-a',
      launchMode: 'primary',
      lastUsed: 'gw-a',
      connections: [
        { id: 'local', kind: 'local', label: 'This device' },
        {
          id: 'gw-a',
          kind: 'remote',
          label: 'Gateway A',
          url: a.url,
          authMode: 'token',
          token: { encoding: 'plain', value: 'tok-a' }
        },
        {
          id: 'gw-b',
          kind: 'remote',
          label: 'Gateway B',
          url: b.url,
          authMode: 'token',
          token: { encoding: 'plain', value: 'tok-b' }
        }
      ]
    }),
    { encoding: 'utf8', mode: 0o600 }
  )

  const { app, page } = await launchDesktop(buildAppEnv(sandbox, { HERMES_DESKTOP_DEV_SERVER: '' }))

  const dump = (tag: string) =>
    fs.writeFileSync(outPath(`${tag}.log`), [`A hits:`, ...a.hits, '', 'B hits:', ...b.hits].join('\n'))

  try {
    await expect.poll(() => statusLabel(page, 'backend'), { timeout: 90_000 }).toBe('0.21.5')
    await page.screenshot({ path: outPath('before-switch.png') })
    const before = await page.evaluate(() => (window as any).hermesDesktop.getVersion())
    expect(before.backendVersion, 'unscoped getVersion resolves the primary (A)').toBe('0.21.5')
    const localVersion: string = before.appVersion
    expect(localVersion, 'the app has a version of its own').toMatch(/^\d+\.\d+/)
    expect(localVersion, "the app never labels itself with the remote's version").not.toBe('0.21.5')
    const localLabel = await statusLabel(page, 'client')
    expect(localLabel, 'the client label shows the local version').toBeTruthy()

    // Real user switch: Gateway B's device popover in the sidebar → "Switch to this machine".
    const bHitsBefore = b.hits.filter(h => h.startsWith('GET /api/health')).length
    await page.getByRole('button', { name: 'Device details and actions: Gateway B' }).click()
    await page.getByRole('button', { name: 'Switch to this machine' }).click()

    let label: null | string = null
    let scoped: { appVersion?: string; backendVersion?: string } = {}

    try {
      await expect
        .poll(async () => (label = await statusLabel(page, 'backend')), {
          message: 'status-bar backend label follows the active connection',
          timeout: 20_000
        })
        .toMatch(/^0\.22\.1/)
    } finally {
      await page.screenshot({ path: outPath('after-switch.png') })
      // The preload half of the fix: a scoped getVersion must reach main.
      scoped = await page.evaluate(() => (window as any).hermesDesktop.getVersion({ connectionId: 'gw-b' }))
      fs.writeFileSync(
        outPath('after-switch.txt'),
        `backend label after switch: ${label}\ngetVersion({connectionId:'gw-b'}): ${JSON.stringify(scoped)}\nB /api/health hits before switch: ${bHitsBefore}, after: ${b.hits.filter(h => h.startsWith('GET /api/health')).length}\n`
      )
    }

    expect(scoped.backendVersion, 'preload forwards the scope, so main resolves B for gw-b').toBe('0.22.1+72')
    expect(scoped.appVersion, 'the app keeps its own version on another machine').toBe(localVersion)
    expect(await statusLabel(page, 'client'), 'the client label stays local').toBe(localLabel)
  } finally {
    dump('final')
    await app.close().catch(() => undefined)
    await a.close()
    await b.close()
    sandbox.cleanup()
  }
})
