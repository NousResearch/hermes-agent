/**
 * Relayed session pop-out in the Webapp (HADESK-151), end to end with two real
 * gateways and a real Chromium browser.
 *
 * Hub serves its Webapp behind the password sign-in gate on 127.0.0.2; Mini is
 * a plain loopback gateway saved in Hub's connection registry and reached only
 * through `/api/relay/<connectionId>`. Proof:
 *  - popping out a Mini session from the Hub opener tab opens a secondary tab
 *    with `?win=secondary&connectionId=<id>&profile=default#/<sessionId>` and
 *    zero credentials in the URL;
 *  - the popped-out tab boots directly on Mini through `/api/relay/<id>/api/ws`,
 *    loads Mini's transcript, runs follow-up turns on Mini's model/gateway
 *    (never Hub's), and survives reload without ever dialing Hub's `/api/ws`
 *    or reaching Mini's origin directly;
 *  - the opener tab stays on Hub with its own conversation untouched;
 *  - deleting Mini closes the popped-out tab's relayed socket, and reopening
 *    that pop-out URL fails closed (`No connection with id "<id>"`) without
 *    falling back to Hub.
 */
import { spawnSync } from 'node:child_process'
import * as fs from 'node:fs'
import { connect, createServer, type Server } from 'node:net'
import * as path from 'node:path'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'

import {
  composer,
  coreAppEnv,
  type CoreSandbox,
  createCoreSandbox,
  DESKTOP_ROOT,
  recordWebSockets,
  REPO_ROOT,
  sandboxProcesses,
  send,
  storedSessionForMarker,
  writeProviderHome
} from './harness'
import { type ScriptedProvider, startScriptedProvider } from './provider'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

const U = (n: number) => `U${n}-popout${nonce}`
const A = (n: number) => `A${n}-popout${nonce}`

const PYTHON = process.env.HERMES_E2E_PYTHON || 'python3'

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

function run(sandbox: CoreSandbox, args: string[]): { code: number | null; output: string } {
  const result = spawnSync(PYTHON, args, {
    cwd: REPO_ROOT,
    env: coreAppEnv(sandbox),
    encoding: 'utf8',
    timeout: 180_000
  })

  return { code: result.status, output: `${result.stdout ?? ''}${result.stderr ?? ''}` }
}

function python(sandbox: CoreSandbox, code: string, ...args: string[]): string {
  const result = run(sandbox, ['-c', code, ...args])
  expect(result.code, result.output).toBe(0)

  return result.output.trim()
}

interface Gateway {
  forwarder: null | Server
  host: string
  model: ScriptedProvider
  origin: string
  sandbox: CoreSandbox
}

function forward(host: string, port: number): Promise<Server> {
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

async function startGateway(
  label: string,
  host: string,
  password: null | string,
  extraProfiles: string[] = []
): Promise<Gateway> {
  const model = await startScriptedProvider()
  const sandbox = createCoreSandbox(label)
  writeProviderHome(sandbox.hermesHome, model.url)

  for (const profile of extraProfiles) {
    writeProviderHome(path.join(sandbox.hermesHome, 'profiles', profile), model.url)
  }

  const port = await freePort('127.0.0.1')
  const origin = `http://${host}:${port}`
  let config = `\nwebapp:\n  enabled: true\n  port: ${port}\n`

  if (password) {
    const hash = python(
      sandbox,
      'import sys; from plugins.dashboard_auth.basic import hash_password; print(hash_password(sys.argv[1]))',
      password
    )

    const secret = python(sandbox, 'import secrets; print(secrets.token_hex(32))')
    config +=
      `  public_url: ${origin}\n` +
      `dashboard:\n  basic_auth:\n    username: owner\n    password_hash: '${hash}'\n    secret: '${secret}'\n`
  }

  fs.appendFileSync(path.join(sandbox.hermesHome, 'config.yaml'), config)
  const started = run(sandbox, ['-m', 'hermes_cli.main', 'webapp', '--no-open', '--skip-build'])
  expect(started.code, started.output).toBe(0)

  return { forwarder: host === '127.0.0.1' ? null : await forward(host, port), host, model, origin, sandbox }
}

async function signIn(page: Page, hub: Gateway, password: string): Promise<void> {
  const response = await page.request.post(`${hub.origin}/auth/password-login`, {
    data: { password, provider: 'basic', username: 'owner' },
    headers: { Origin: hub.origin }
  })

  expect(response.status(), await response.text()).toBe(200)
}

test('popping out a relayed session in Webapp boots directly on the relayed gateway and fails closed after removal', async () => {
  test.skip(process.platform !== 'linux', 'uses 127.0.0.0/8 loopback aliases')
  test.setTimeout(420_000)
  test.skip(!fs.existsSync(path.join(DESKTOP_ROOT, 'dist-webapp/index.html')), 'needs apps/desktop/dist-webapp')

  const gateways: Gateway[] = []
  let browser: Browser | null = null

  try {
    const password = `pass-${nonce}`
    const hub = await startGateway('popout-hub', '127.0.0.2', password)
    gateways.push(hub)
    const mini = await startGateway('popout-mini', '127.0.0.1', null)
    gateways.push(mini)

    const miniToken = fs.readFileSync(path.join(mini.sandbox.hermesHome, 'webapp', 'session-token'), 'utf8').trim()
    expect(miniToken.length).toBeGreaterThan(20)

    browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
    const context = await browser.newContext({ viewport: { width: 1280, height: 820 } })
    const page = await context.newPage()
    const hubWs = recordWebSockets(page)

    await signIn(page, hub, password)

    // Save Mini in Hub's registry via the Webapp API.
    const saveRes = await page.request.post(`${hub.origin}/api/gateway-connections`, {
      data: { authMode: 'token', kind: 'remote', label: 'Mini', token: miniToken, url: mini.origin },
      headers: { Origin: hub.origin }
    })
    expect(saveRes.status(), await saveRes.text()).toBe(200)
    const saveBody = (await saveRes.json()) as { connection: { id: string } }
    const id = saveBody.connection.id
    expect(id).toBeTruthy()

    // Open Hub in the opener tab and send a live turn on Mini via the Portal sidebar.
    await page.goto(`${hub.origin}/`)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    const miniAgentGroup = page
      .getByRole('group', { name: 'Mini', exact: true })
      .and(page.locator('[data-slot="agent-group"]'))
    await expect(miniAgentGroup).toBeVisible({ timeout: 60_000 })
    await miniAgentGroup.getByRole('button', { name: 'New chat with this agent: Mini', exact: true }).click()
    mini.model.script(U(1), [{ text: [`${A(1)} `, 'answered ', 'on ', 'Mini'] }])
    await send(page, `${U(1)} start on mini`, 'Enter', hubWs)
    await expect(page.getByText(`${A(1)} answered on Mini`).first()).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => storedSessionForMarker(mini.sandbox, 'default', U(1))).not.toBeNull()
    const miniSessionId = storedSessionForMarker(mini.sandbox, 'default', U(1))!
    expect(storedSessionForMarker(hub.sandbox, 'default', U(1))).toBeNull()

    // Now start and view a Hub chat in the opener tab so the opener is actively on Hub.
    // Once main holds a chat, the agent "+" stacks a new tab asynchronously (HADESK-437).
    const hubAgentGroup = page.getByRole('group', { name: 'Hermes · This device' })
    await hubAgentGroup.getByRole('button', { name: 'New chat with this agent: Hermes' }).click()
    await expect(page.getByRole('tab', { name: 'Untitled chat', selected: true })).toBeVisible({ timeout: 30_000 })
    hub.model.script(U(0), [{ text: [`${A(0)} `, 'answered ', 'on ', 'Hub'] }])
    await send(page, `${U(0)} stay on hub`, 'Enter', hubWs)
    await expect(page.getByText(`${A(0)} answered on Hub`).first()).toBeVisible({ timeout: 120_000 })
    const openerUrlBeforePopout = page.url()

    // Capture every network request & WebSocket opened by the popped-out tab.
    const popupRequests: string[] = []
    const popupSocketUrls: string[] = []
    let popupWs: ReturnType<typeof recordWebSockets> | null = null
    const popupPromise = new Promise<Page>(resolve => {
      context.once('page', opened => {
        popupWs = recordWebSockets(opened)
        opened.on('request', req => popupRequests.push(req.url()))
        opened.on('websocket', sock => popupSocketUrls.push(sock.url()))
        resolve(opened)
      })
    })

    // Pop out Mini's session from the Hub opener's real Portal sidebar (Ctrl+Shift+Click),
    // exercising the full UI -> openSession -> openSessionInNewWindow -> browser bridge -> window.open path.
    const miniRow = miniAgentGroup.getByRole('button', { name: new RegExp(U(1)) }).first()
    await expect(miniRow).toBeVisible({ timeout: 60_000 })
    await miniRow.click({ modifiers: ['Control', 'Shift'] })

    const popup = await popupPromise
    await expect(popup.getByText(`${A(1)} answered on Mini`).first()).toBeVisible({ timeout: 120_000 })
    await expect(composer(popup)).toBeVisible({ timeout: 60_000 })

    // URL carries validated connectionId + profile + session route and zero tokens.
    const popoutUrl = new URL(popup.url())
    expect(popoutUrl.searchParams.get('win')).toBe('secondary')
    expect(popoutUrl.searchParams.get('connectionId')).toBe(id)
    expect(popoutUrl.searchParams.get('profile')).toBe('default')
    expect(popoutUrl.hash).toBe(`#/${encodeURIComponent(miniSessionId)}`)
    expect(popoutUrl.href).not.toContain(miniToken)

    // Pop-out reaches Mini strictly through Hub's /api/relay/<id> and never dials Hub's local /api/ws.
    expect(
      popupSocketUrls.some(url => url.startsWith(`ws://${hub.host}:`) && url.includes(`/api/relay/${id}/api/ws`))
    ).toBe(true)
    expect(popupSocketUrls.filter(url => url.includes('/api/ws') && !url.includes(`/api/relay/${id}/`))).toEqual([])
    expect(popupRequests.filter(url => url.startsWith(mini.origin))).toEqual([])
    expect(popupSocketUrls.filter(url => url.startsWith(`ws://${mini.host}:`))).toEqual([])

    // Send a follow-up prompt in the popped-out tab: Mini answers, Hub never sees it.
    mini.model.script(U(2), [{ text: [`${A(2)} `, 'popped ', 'out ', 'on ', 'Mini'] }])
    await send(popup, `${U(2)} follow up from popout`, 'Enter', popupWs!)
    await expect(popup.getByText(`${A(2)} popped out on Mini`).first()).toBeVisible({ timeout: 120_000 })
    expect(mini.model.completions.some(completion => completion.marker === U(2))).toBe(true)
    expect(hub.model.completions.some(completion => completion.marker === U(2))).toBe(false)

    // Reloading the popped-out tab restores Mini's session cleanly without dialing Hub's local /api/ws.
    await popup.reload()
    await expect(popup.getByText(`${A(2)} popped out on Mini`).first()).toBeVisible({ timeout: 120_000 })
    expect(popupSocketUrls.filter(url => url.includes('/api/ws') && !url.includes(`/api/relay/${id}/`))).toEqual([])

    // Opener tab stayed on Hub with Hub's conversation untouched.
    expect(page.url()).toBe(openerUrlBeforePopout)
    await expect(page.getByText(`${A(0)} answered on Hub`).first()).toBeVisible()

    // Deleting Mini closes the popped-out tab's relayed socket.
    const relayedSockets = popupWs!.sockets.filter(socket => socket.url.includes(`/api/relay/${id}/`) && !socket.closed)
    expect(relayedSockets.length).toBeGreaterThan(0)
    const removed = await page.request.delete(`${hub.origin}/api/gateway-connections/${id}`, {
      headers: { Origin: hub.origin }
    })
    expect(removed.status(), await removed.text()).toBe(200)
    await expect
      .poll(() => relayedSockets.every(socket => socket.closed), {
        timeout: 30_000,
        message: 'removing Mini closed the popped-out relayed sockets'
      })
      .toBe(true)
    await popup.close()

    // Reopening the popped-out URL after Mini was deleted fails closed without falling back to Hub.
    const stalePopup = await context.newPage()
    const staleSockets: string[] = []
    stalePopup.on('websocket', sock => staleSockets.push(sock.url()))
    await stalePopup.goto(popoutUrl.href)
    await expect(stalePopup.getByText(`No connection with id "${id}"`).first()).toBeVisible({ timeout: 60_000 })
    expect(staleSockets.filter(url => url.includes('/api/ws'))).toEqual([])
    await stalePopup.close()
    await context.close()
  } finally {
    await browser?.close().catch(() => undefined)

    for (const gateway of gateways) {
      for (const proc of sandboxProcesses(gateway.sandbox)) {
        try {
          process.kill(proc.pid, 'SIGKILL')
        } catch {
          /* already gone */
        }
      }

      gateway.forwarder?.close()
      await gateway.model.close()
      gateway.sandbox.cleanup()
    }
  }
})

test('remote chat URLs stay portable without stale ?profile= and remote Open in new window boots onto Mini (HADESK-577, HADESK-578)', async () => {
  test.skip(process.platform !== 'linux', 'uses 127.0.0.0/8 loopback aliases')
  test.setTimeout(420_000)
  test.skip(!fs.existsSync(path.join(DESKTOP_ROOT, 'dist-webapp/index.html')), 'needs apps/desktop/dist-webapp')

  const gateways: Gateway[] = []
  let browser: Browser | null = null

  try {
    const password = `pass-url-${nonce}`
    const hub = await startGateway('remote-url-hub', '127.0.0.2', password, ['work'])
    gateways.push(hub)
    const mini = await startGateway('remote-url-mini', '127.0.0.1', null)
    gateways.push(mini)

    const miniToken = fs.readFileSync(path.join(mini.sandbox.hermesHome, 'webapp', 'session-token'), 'utf8').trim()
    expect(miniToken.length).toBeGreaterThan(20)

    browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
    const context = await browser.newContext({ viewport: { width: 1280, height: 820 } })
    const page = await context.newPage()
    const hubWs = recordWebSockets(page)

    await signIn(page, hub, password)
    const saveRes = await page.request.post(`${hub.origin}/api/gateway-connections`, {
      data: { authMode: 'token', kind: 'remote', label: 'Mini', token: miniToken, url: mini.origin },
      headers: { Origin: hub.origin }
    })
    expect(saveRes.status(), await saveRes.text()).toBe(200)
    const id = ((await saveRes.json()) as { connection: { id: string } }).connection.id
    expect(id).toBeTruthy()

    // Boot Hub Webapp explicitly on ?profile=work (matching the reported screenshot setup).
    await page.goto(`${hub.origin}/?profile=work#/`)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => new URL(page.url()).searchParams.get('profile')).toBe('work')

    // Start a live chat on Mini from the Portal sidebar while ?profile=work is in the address bar.
    const miniAgentGroup = page
      .getByRole('group', { name: 'Mini', exact: true })
      .and(page.locator('[data-slot="agent-group"]'))
    await expect(miniAgentGroup).toBeVisible({ timeout: 60_000 })
    await miniAgentGroup.getByRole('button', { name: 'New chat with this agent: Mini', exact: true }).click()
    mini.model.script(U(10), [{ text: [`${A(10)} `, 'remote ', 'url ', 'ok'] }])
    await send(page, `${U(10)} remote url check`, 'Enter', hubWs)
    await expect(page.getByText(`${A(10)} remote url ok`).first()).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => storedSessionForMarker(mini.sandbox, 'default', U(10))).not.toBeNull()
    const miniSessionId = storedSessionForMarker(mini.sandbox, 'default', U(10))!

    // HADESK-577: URL drops stale ?profile=work and carries the remote owner on the hash route.
    await expect.poll(() => new URL(page.url()).searchParams.has('profile')).toBe(false)
    const remoteChatUrl = new URL(page.url())
    expect(remoteChatUrl.hash).toBe(
      `#/${encodeURIComponent(miniSessionId)}?connection=${encodeURIComponent(id)}&profile=default`
    )

    // Opening that exact URL in a brand-new BrowserContext with empty localStorage (and a saved local
    // default profile set to `work`) loads Mini's transcript cleanly without stamping ?profile=work back.
    const freshContext = await browser.newContext({ viewport: { width: 1280, height: 820 } })
    const freshPage = await freshContext.newPage()
    const freshWs = recordWebSockets(freshPage)
    await signIn(freshPage, hub, password)
    await freshPage.addInitScript(() => {
      window.localStorage.setItem(
        'hermes:webapp:default-profile:/',
        JSON.stringify({ connectionId: 'local', profile: 'work' })
      )
    })
    await freshPage.goto(remoteChatUrl.href)
    await expect(freshPage.getByText(`${A(10)} remote url ok`).first()).toBeVisible({ timeout: 120_000 })
    expect(new URL(freshPage.url()).searchParams.has('profile')).toBe(false)
    mini.model.script(U(11), [{ text: [`${A(11)} `, 'fresh ', 'device ', 'reply'] }])
    await send(freshPage, `${U(11)} reply from fresh device`, 'Enter', freshWs)
    await expect(freshPage.getByText(`${A(11)} fresh device reply`).first()).toBeVisible({ timeout: 120_000 })
    expect(mini.model.completions.some(completion => completion.marker === U(11))).toBe(true)
    expect(hub.model.completions.some(completion => completion.marker === U(11))).toBe(false)
    await freshContext.close()

    // Also verify clicking an existing Mini session from the sidebar while ?profile=work is in the address bar.
    await page.goto(`${hub.origin}/?profile=work#/`)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => new URL(page.url()).searchParams.get('profile')).toBe('work')
    const existingMiniRow = miniAgentGroup.getByRole('button', { name: new RegExp(U(10)) }).first()
    await expect(existingMiniRow).toBeVisible({ timeout: 60_000 })
    await existingMiniRow.click()
    await expect(page.getByText(`${A(10)} remote url ok`).first()).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => new URL(page.url()).searchParams.has('profile')).toBe(false)
    expect(new URL(page.url()).hash).toBe(
      `#/${encodeURIComponent(miniSessionId)}?connection=${encodeURIComponent(id)}&profile=default`
    )

    // HADESK-578: Open in new window from Mini's agent menu opens a full-chrome peer tab on Mini.
    const peerSocketUrls: string[] = []
    let peerWs: ReturnType<typeof recordWebSockets> | null = null
    const peerPromise = context.waitForEvent('page', { timeout: 30_000 })
    context.once('page', opened => {
      peerWs = recordWebSockets(opened)
      opened.on('websocket', sock => peerSocketUrls.push(sock.url()))
    })
    await miniAgentGroup.hover()
    await miniAgentGroup.getByRole('button', { name: 'Agent actions: Mini', exact: true }).click()
    await page.getByRole('menuitem', { name: 'New window' }).click()

    const peerPage = await peerPromise
    await expect(composer(peerPage)).toBeVisible({ timeout: 120_000 })
    await expect(peerPage.getByRole('navigation', { name: 'Hermes' })).toBeVisible({ timeout: 30_000 })
    const peerUrl = new URL(peerPage.url())
    expect(peerUrl.searchParams.get('peer')).toBe('1')
    expect(peerUrl.searchParams.get('profileWindow')).toBe('1')
    expect(peerUrl.searchParams.get('connectionId')).toBe(id)
    expect(peerUrl.searchParams.get('profile')).toBe('default')
    expect(peerUrl.searchParams.has('win')).toBe(false)
    expect(peerUrl.hash).toBe('#/')
    expect(peerUrl.href).not.toContain(miniToken)
    await expect
      .poll(() => peerSocketUrls.some(url => url.includes(`/api/relay/${id}/api/ws`)), { timeout: 30_000 })
      .toBe(true)
    expect(peerSocketUrls.filter(url => url.startsWith(`ws://${mini.host}:`))).toEqual([])

    // Sending a prompt in the new remote-agent window runs on Mini, never Hub.
    mini.model.script(U(12), [{ text: [`${A(12)} `, 'peer ', 'window ', 'mini'] }])
    await send(peerPage, `${U(12)} from remote agent window`, 'Enter', peerWs!)
    await expect(peerPage.getByText(`${A(12)} peer window mini`).first()).toBeVisible({ timeout: 120_000 })
    expect(mini.model.completions.some(completion => completion.marker === U(12))).toBe(true)
    expect(hub.model.completions.some(completion => completion.marker === U(12))).toBe(false)
    await peerPage.close()
    await context.close()
  } finally {
    await browser?.close().catch(() => undefined)

    for (const gateway of gateways) {
      for (const proc of sandboxProcesses(gateway.sandbox)) {
        try {
          process.kill(proc.pid, 'SIGKILL')
        } catch {
          /* already gone */
        }
      }

      gateway.forwarder?.close()
      await gateway.model.close()
      gateway.sandbox.cleanup()
    }
  }
})
