/**
 * Webapp New chat picker URL syncing and reload continuity (HADESK-647), end to
 * end with two real gateways and a real Chromium browser.
 *
 * Hub serves its Webapp behind password sign-in on 127.0.0.2 with extra local
 * profiles (`work`, `notes`); Mini runs on 127.0.0.1 with extra profile
 * `reviewer` and is reached solely through Hub's `/api/relay/<id>`.
 *
 * Proof:
 *  - picking a local (`This device`) agent from the New chat split-button
 *    picker updates the address bar to `?profile=<name>#/`, survives reload,
 *    and routes the first message to that exact local profile;
 *  - picking a remote (`Mini`) agent strips any contradicting `?profile=` and
 *    updates the hash to `#/?connection=<id>&profile=<profile>`, survives both
 *    reload and a cold tab with a competing saved local default, and routes
 *    the first message exclusively to Mini's target profile;
 *  - switching back from a remote draft URL to a local agent clears the hash
 *    query and restores `?profile=<local>#/`;
 *  - stacking a new tab via an agent card's `+` when main already holds a chat
 *    does not rewrite the main chat's URL.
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

const U = (n: number) => `U${n}-drafturl${nonce}`
const A = (n: number) => `A${n}-drafturl${nonce}`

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

async function pickNewChatAgent(page: Page, optionLabel: string): Promise<void> {
  const picker = page.getByRole('combobox', { name: /^New chat in:/i })
  await expect(picker).toBeVisible({ timeout: 60_000 })
  await picker.click()
  const option = page.getByRole('option', { name: optionLabel })
  await expect(option).toBeVisible({ timeout: 30_000 })
  await option.click()
}

test('New chat picker syncs local ?profile= and remote #/?connection=...&profile=... URLs across reloads', async () => {
  test.skip(process.platform !== 'linux', 'uses 127.0.0.0/8 loopback aliases')
  test.setTimeout(420_000)
  test.skip(!fs.existsSync(path.join(DESKTOP_ROOT, 'dist-webapp/index.html')), 'needs apps/desktop/dist-webapp')

  const gateways: Gateway[] = []
  let browser: Browser | null = null

  try {
    const password = `pass-${nonce}`
    const hub = await startGateway('drafturl-hub', '127.0.0.2', password, ['work', 'notes'])
    gateways.push(hub)
    const mini = await startGateway('drafturl-mini', '127.0.0.1', null, ['reviewer'])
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
    const { connection } = (await saveRes.json()) as { connection: { id: string } }
    const id = connection.id
    expect(id).toBeTruthy()

    await page.goto(`${hub.origin}/`)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect(page.getByRole('group', { name: 'reviewer · Mini' })).toBeVisible({ timeout: 60_000 })

    // 1. Pick local `work` -> URL becomes ?profile=work#/, survives reload, and routes send to Hub `work`.
    await pickNewChatAgent(page, 'work · This device')
    await expect
      .poll(() => {
        const u = new URL(page.url())

        return `${u.search}${u.hash}`
      })
      .toBe('?profile=work#/')

    await page.reload()
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect
      .poll(() => {
        const u = new URL(page.url())

        return `${u.search}${u.hash}`
      })
      .toBe('?profile=work#/')

    hub.model.script(U(1), [{ text: [`${A(1)} `, 'answered ', 'in ', 'work'] }])
    await send(page, `${U(1)} local work draft`, 'Enter', hubWs)
    await expect(page.getByText(`${A(1)} answered in work`).first()).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => storedSessionForMarker(hub.sandbox, 'work', U(1))).not.toBeNull()
    const workSessionId = storedSessionForMarker(hub.sandbox, 'work', U(1))!
    expect(storedSessionForMarker(hub.sandbox, 'default', U(1))).toBeNull()
    await expect
      .poll(() => {
        const u = new URL(page.url())

        return `${u.search}${u.hash}`
      })
      .toBe(`?profile=work#/${encodeURIComponent(workSessionId)}`)

    // 2. Pick local `Hermes` (default) while saved local default is `work` -> URL becomes ?profile=default#/,
    //    survives reload, and sends to Hub `default`.
    await pickNewChatAgent(page, 'Hermes · This device')
    await expect
      .poll(() => {
        const u = new URL(page.url())

        return `${u.search}${u.hash}`
      })
      .toBe('?profile=default#/')

    await page.reload()
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect
      .poll(() => {
        const u = new URL(page.url())

        return `${u.search}${u.hash}`
      })
      .toBe('?profile=default#/')

    hub.model.script(U(2), [{ text: [`${A(2)} `, 'answered ', 'in ', 'default'] }])
    await send(page, `${U(2)} local default draft`, 'Enter', hubWs)
    await expect(page.getByText(`${A(2)} answered in default`).first()).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => storedSessionForMarker(hub.sandbox, 'default', U(2))).not.toBeNull()
    expect(storedSessionForMarker(hub.sandbox, 'work', U(2))).toBeNull()

    // 3. Pick remote `reviewer · Mini` from ?profile=default -> strips ?profile=, updates hash to
    //    #/?connection=<id>&profile=reviewer, and survives reload.
    const expectedRemoteDraft = `#/?connection=${encodeURIComponent(id)}&profile=reviewer`
    await pickNewChatAgent(page, 'reviewer · Mini')
    await expect
      .poll(() => {
        const u = new URL(page.url())

        return `${u.search}${u.hash}`
      })
      .toBe(expectedRemoteDraft)

    await page.reload()
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect(page.getByRole('group', { name: 'reviewer · Mini' }).locator('[data-active-agent]')).toBeVisible({
      timeout: 30_000
    })
    await expect(page.getByRole('group', { name: 'Hermes · This device' }).locator('[data-active-agent]')).toHaveCount(
      0
    )
    await expect
      .poll(() => {
        const u = new URL(page.url())

        return `${u.search}${u.hash}`
      })
      .toBe(expectedRemoteDraft)

    // 4. Open that remote draft URL directly in a fresh tab with a competing saved local default (`work`)
    //    and send: Mini's `reviewer` profile receives and stores the turn; Hub never sees it.
    const coldTab = await context.newPage()
    const coldWs = recordWebSockets(coldTab)
    await coldTab.addInitScript(() => {
      window.localStorage.setItem(
        'hermes:webapp:default-profile:/',
        JSON.stringify({ connectionId: 'local', profile: 'work' })
      )
    })
    await coldTab.goto(`${hub.origin}/${expectedRemoteDraft}`)
    await expect(composer(coldTab)).toBeVisible({ timeout: 120_000 })
    await expect
      .poll(() => coldWs.sockets.some(socket => socket.url.includes(`/api/relay/${id}/api/ws`) && !socket.closed), {
        timeout: 60_000
      })
      .toBe(true)
    await expect(coldTab.getByRole('group', { name: 'reviewer · Mini' }).locator('[data-active-agent]')).toBeVisible({
      timeout: 30_000
    })
    await expect(
      coldTab.getByRole('group', { name: 'Hermes · This device' }).locator('[data-active-agent]')
    ).toHaveCount(0)
    const coldUrl = new URL(coldTab.url())
    expect(coldUrl.search).toBe('')
    expect(coldUrl.hash).toBe(expectedRemoteDraft)

    mini.model.script(U(3), [{ text: [`${A(3)} `, 'answered ', 'by ', 'reviewer'] }])
    await send(coldTab, `${U(3)} cold remote draft`, 'Enter', coldWs)
    await expect(coldTab.getByText(`${A(3)} answered by reviewer`).first()).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => storedSessionForMarker(mini.sandbox, 'reviewer', U(3))).not.toBeNull()
    const miniReviewerSessionId = storedSessionForMarker(mini.sandbox, 'reviewer', U(3))!
    expect(storedSessionForMarker(mini.sandbox, 'default', U(3))).toBeNull()
    expect(storedSessionForMarker(hub.sandbox, 'work', U(3))).toBeNull()
    expect(storedSessionForMarker(hub.sandbox, 'default', U(3))).toBeNull()
    await expect
      .poll(() => {
        const u = new URL(coldTab.url())

        return `${u.search}${u.hash}`
      })
      .toBe(`#/${encodeURIComponent(miniReviewerSessionId)}?connection=${encodeURIComponent(id)}&profile=reviewer`)
    await coldTab.close()

    // 5. From the remote draft URL, pick local `notes · This device` -> clears hash query and writes ?profile=notes#/.
    await pickNewChatAgent(page, 'notes · This device')
    await expect
      .poll(() => {
        const u = new URL(page.url())

        return `${u.search}${u.hash}`
      })
      .toBe('?profile=notes#/')

    // 6. Send on `notes`, then stack a new tab from Mini's agent card `+` -> main chat URL stays untouched.
    hub.model.script(U(4), [{ text: [`${A(4)} `, 'answered ', 'in ', 'notes'] }])
    await send(page, `${U(4)} local notes chat`, 'Enter', hubWs)
    await expect(page.getByText(`${A(4)} answered in notes`).first()).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => storedSessionForMarker(hub.sandbox, 'notes', U(4))).not.toBeNull()
    const notesSessionId = storedSessionForMarker(hub.sandbox, 'notes', U(4))!
    const expectedNotesChatUrl = `?profile=notes#/${encodeURIComponent(notesSessionId)}`
    await expect
      .poll(() => {
        const u = new URL(page.url())

        return `${u.search}${u.hash}`
      })
      .toBe(expectedNotesChatUrl)

    const miniDefaultGroup = page
      .getByRole('group', { name: 'Mini', exact: true })
      .and(page.locator('[data-slot="agent-group"]'))
    await expect(miniDefaultGroup).toBeVisible({ timeout: 60_000 })
    await miniDefaultGroup.getByRole('button', { name: 'New chat with this agent: Mini', exact: true }).click()
    await expect(page.getByRole('tab', { name: 'Untitled chat', selected: true })).toBeVisible({ timeout: 30_000 })
    const afterStackUrl = new URL(page.url())
    expect(`${afterStackUrl.search}${afterStackUrl.hash}`).toBe(expectedNotesChatUrl)
    mini.model.script(U(5), [{ text: [`${A(5)} `, 'stacked ', 'on ', 'Mini'] }])
    await send(page, `${U(5)} stacked mini default`, 'Enter', hubWs)
    await expect(page.getByText(`${A(5)} stacked on Mini`).first()).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => storedSessionForMarker(mini.sandbox, 'default', U(5))).not.toBeNull()
    expect(storedSessionForMarker(mini.sandbox, 'reviewer', U(5))).toBeNull()
    expect(storedSessionForMarker(hub.sandbox, 'notes', U(5))).toBeNull()
    expect(storedSessionForMarker(hub.sandbox, 'default', U(5))).toBeNull()
    const afterSendUrl = new URL(page.url())
    expect(`${afterSendUrl.search}${afterSendUrl.hash}`).toBe(expectedNotesChatUrl)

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
