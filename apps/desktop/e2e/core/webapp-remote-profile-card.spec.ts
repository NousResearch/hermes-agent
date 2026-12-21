/**
 * Remote-only profile card at rest while "This device" is primary (HADESK-374 / #163865),
 * end to end with two real gateways (`Hub` + `Mini`) and a real Chromium browser.
 *
 * Hub ("This device") has ONLY the `default` profile with 55 recent local chats
 * (exceeding the 50-row sidebar page cap). Mini is a saved remote gateway reached
 * through `/api/relay/<connectionId>` with a remote-only named profile `agent-a`
 * (which does NOT exist on Hub) holding older unpinned chats, a pinned chat, and
 * an archived chat.
 *
 * Proof:
 *  - On cold load AND after a full page reload while "This device" is primary,
 *    `agent-a · Mini`'s card in the Portal Agents sidebar displays `agent-a`'s
 *    unpinned chats immediately at rest (not empty, not starved behind Hub's 55
 *    newer local chats);
 *  - Opening `agent-a`'s unpinned chat loads its transcript from Mini through
 *    `/api/relay/<id>/...`;
 *  - Restoring `agent-a`'s archived chat from Settings -> Sessions routes to
 *    Mini's relay (`connectionId = mini`) rather than Hub's local gateway;
 *  - ZERO requests hit Hub's local gateway with `Profile 'agent-a' does not exist`.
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
  REPO_ROOT,
  sandboxProcesses,
  writeProviderHome
} from './harness'
import { type ScriptedProvider, startScriptedProvider } from './provider'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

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

function run(
  sandbox: CoreSandbox,
  args: string[],
  extraEnv: Record<string, string> = {}
): { code: number | null; output: string } {
  const result = spawnSync(PYTHON, args, {
    cwd: REPO_ROOT,
    env: { ...coreAppEnv(sandbox), ...extraEnv },
    encoding: 'utf8',
    timeout: 180_000
  })

  return { code: result.status, output: `${result.stdout ?? ''}${result.stderr ?? ''}` }
}

function python(sandbox: CoreSandbox, code: string, extraEnv: Record<string, string> = {}, ...args: string[]): string {
  const result = run(sandbox, ['-c', code, ...args], extraEnv)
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

function seedLocalChats(sandbox: CoreSandbox, count: number): void {
  const script = `
import os, sqlite3
from pathlib import Path
from gateway.owner_identity import host_owner_subject
from hermes_state import SessionDB

home = Path(os.environ["HERMES_HOME"])
count = int(os.environ["SEED_COUNT"])
owner = host_owner_subject()
SessionDB(home / "state.db").close()
conn = sqlite3.connect(str(home / "state.db"))
try:
    base = 1_750_000_000.0
    for i in range(1, count + 1):
        sid = f"hub-local-{i:03d}"
        ts = base + float(i * 10)
        conn.execute(
            "INSERT INTO sessions (id, source, user_id, model, started_at, last_activity_at, title, "
            "message_count, tool_call_count, input_tokens, output_tokens, pinned, archived) "
            "VALUES (?, 'desktop', ?, 'test-model', ?, ?, ?, 2, 0, 100, 50, 0, 0)",
            (sid, owner, ts, ts, f"Hub Local Chat #{i:03d}"),
        )
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
            (sid, f"local chat message {i:03d}", ts),
        )
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'assistant', ?, ?)",
            (sid, f"local reply {i:03d}", ts + 1.0),
        )
    conn.commit()
finally:
    conn.close()
`
  python(sandbox, script, { SEED_COUNT: String(count) })
}

function seedRemoteOnlyProfile(sandbox: CoreSandbox, profileName: string, modelUrl: string, marker: string): void {
  const profileDir = path.join(sandbox.hermesHome, 'profiles', profileName)
  fs.mkdirSync(profileDir, { recursive: true })
  writeProviderHome(profileDir, modelUrl)

  const script = `
import os, sqlite3
from pathlib import Path
from gateway.owner_identity import host_owner_subject
from hermes_state import SessionDB

profile_dir = Path(os.environ["PROFILE_DIR"])
marker = os.environ["MARKER"]
owner = host_owner_subject()
SessionDB(profile_dir / "state.db").close()
conn = sqlite3.connect(str(profile_dir / "state.db"))
try:
    rows = [
        (f"remote-unpinned-1-{marker}", 1_740_000_030.0, f"Remote Unpinned Alpha {marker}", 0, 0, f"Alpha transcript body {marker}"),
        (f"remote-unpinned-2-{marker}", 1_740_000_020.0, f"Remote Unpinned Beta {marker}", 0, 0, f"Beta transcript body {marker}"),
        (f"remote-pinned-1-{marker}", 1_740_000_010.0, f"Remote Pinned Gamma {marker}", 1, 0, f"Gamma transcript body {marker}"),
        (f"remote-archived-1-{marker}", 1_740_000_005.0, f"Remote Archived Delta {marker}", 0, 1, f"Delta transcript body {marker}"),
    ]
    for sid, ts, title, pinned, archived, body in rows:
        conn.execute(
            "INSERT INTO sessions (id, source, user_id, model, started_at, last_activity_at, title, "
            "message_count, tool_call_count, input_tokens, output_tokens, pinned, archived) "
            "VALUES (?, 'desktop', ?, 'test-model', ?, ?, ?, 2, 0, 100, 50, ?, ?)",
            (sid, owner, ts, ts, title, pinned, archived),
        )
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
            (sid, f"Prompt for {title}", ts),
        )
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'assistant', ?, ?)",
            (sid, body, ts + 1.0),
        )
    conn.commit()
finally:
    conn.close()
`
  python(sandbox, script, { MARKER: marker, PROFILE_DIR: profileDir })
}

async function startGateway(
  label: string,
  host: string,
  password: null | string,
  seed?: (sandbox: CoreSandbox, modelUrl: string) => void
): Promise<Gateway> {
  const model = await startScriptedProvider()
  const sandbox = createCoreSandbox(label)
  writeProviderHome(sandbox.hermesHome, model.url)
  seed?.(sandbox, model.url)

  const port = await freePort('127.0.0.1')
  const origin = `http://${host}:${port}`
  let config = `\nwebapp:\n  enabled: true\n  port: ${port}\n`

  if (password) {
    const hash = python(
      sandbox,
      'import sys; from plugins.dashboard_auth.basic import hash_password; print(hash_password(sys.argv[1]))',
      {},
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

test('remote-only profile card shows unpinned chats at rest while This device is primary and routes mutations to its owning gateway', async () => {
  test.skip(process.platform !== 'linux', 'uses 127.0.0.0/8 loopback aliases')
  test.setTimeout(420_000)
  test.skip(!fs.existsSync(path.join(DESKTOP_ROOT, 'dist-webapp/index.html')), 'needs apps/desktop/dist-webapp')

  const gateways: Gateway[] = []
  let browser: Browser | null = null

  try {
    const password = `pass-${nonce}`
    const hub = await startGateway('remote-card-hub', '127.0.0.2', password, sandbox => {
      seedLocalChats(sandbox, 55)
    })
    gateways.push(hub)

    const mini = await startGateway('remote-card-mini', '127.0.0.1', null, (sandbox, modelUrl) => {
      seedRemoteOnlyProfile(sandbox, 'agent-a', modelUrl, nonce)
    })
    gateways.push(mini)

    const miniToken = fs.readFileSync(path.join(mini.sandbox.hermesHome, 'webapp', 'session-token'), 'utf8').trim()
    expect(miniToken.length).toBeGreaterThan(20)

    browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
    const context = await browser.newContext({ viewport: { width: 1280, height: 820 } })
    const page = await context.newPage()

    const localMissingProfileErrors: string[] = []
    const remoteMutationUrls: string[] = []
    page.on('response', async res => {
      const url = res.url()
      if (url.includes('/api/relay/') && url.includes('/api/sessions/remote-archived-1-')) {
        remoteMutationUrls.push(`${res.request().method()} ${res.status()} ${new URL(url).pathname}${new URL(url).search}`)
      }
      if (res.status() >= 400 && url.startsWith(hub.origin)) {
        const text = await res.text().catch(() => '')

        if (/Profile ['"]?agent-a['"]? does not exist/i.test(text)) {
          localMissingProfileErrors.push(`${res.status()} ${url} -> ${text}`)
        }
      }
    })

    await signIn(page, hub, password)

    // Register Mini in Hub's gateway connections registry while Hub ("This device") remains primary.
    const saveRes = await page.request.post(`${hub.origin}/api/gateway-connections`, {
      data: { authMode: 'token', kind: 'remote', label: 'Mini', token: miniToken, url: mini.origin },
      headers: { Origin: hub.origin }
    })
    expect(saveRes.status(), await saveRes.text()).toBe(200)

    // Cold load Hub while "This device" is primary.
    await page.goto(`${hub.origin}/`)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    // Remote-only profile card `agent-a · Mini` must appear AND list its unpinned chats at rest,
    // even though Hub ("This device") has 55 newer local chats exceeding the 50-row sidebar cap.
    const remoteAgentGroup = page.getByRole('group', { name: 'agent-a · Mini' })
    await expect(remoteAgentGroup).toBeVisible({ timeout: 60_000 })

    const unpinnedAlpha = remoteAgentGroup.getByRole('button', { name: new RegExp(`Remote Unpinned Alpha ${nonce}`) }).first()
    const unpinnedBeta = remoteAgentGroup.getByRole('button', { name: new RegExp(`Remote Unpinned Beta ${nonce}`) }).first()
    await expect(unpinnedAlpha).toBeVisible({ timeout: 60_000 })
    await expect(unpinnedBeta).toBeVisible({ timeout: 60_000 })

    // Full page reload while "This device" is still primary: remote-only card stays populated at rest.
    await page.reload()
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect(remoteAgentGroup).toBeVisible({ timeout: 60_000 })
    await expect(unpinnedAlpha).toBeVisible({ timeout: 60_000 })

    // Clicking the unpinned remote-only chat loads its transcript from Mini through Hub's relay.
    await unpinnedAlpha.click()
    await expect(page.getByText(`Alpha transcript body ${nonce}`).first()).toBeVisible({ timeout: 60_000 })

    // Switch active conversation back to Hub ("This device") before restoring Mini's archived
    // `agent-a` chat from Settings -> Sessions so we prove the restore PATCH + mutation-snapshot
    // route to Mini's relay even while "This device" is active.
    const hubAgentGroup = page.getByRole('group', { name: 'Hermes · This device' })
    await hubAgentGroup.getByRole('button', { name: /Hub Local Chat #055/ }).first().click()
    await expect(page.getByText('local reply 055').first()).toBeVisible({ timeout: 60_000 })

    await page.goto(`${hub.origin}/#/settings?tab=sessions`)
    const main = page.getByRole('main')
    const viewArchiveBtn = main.getByRole('button', { name: 'View archive' })
    await expect(viewArchiveBtn).toBeVisible({ timeout: 30_000 })
    await viewArchiveBtn.click()
    const archivedDeltaTitle = main.getByText(`Remote Archived Delta ${nonce}`).first()
    await expect(archivedDeltaTitle).toBeVisible({ timeout: 60_000 })

    const archivedRow = archivedDeltaTitle.locator('xpath=ancestor::*[.//button[normalize-space()="Unarchive"]][1]')
    await archivedRow.getByRole('button', { name: 'Unarchive' }).click()
    await expect(archivedDeltaTitle).not.toBeVisible({ timeout: 15_000 })

    // Verify both the fencing mutation-snapshot read and the unarchive PATCH went to Mini's relay.
    expect(remoteMutationUrls.some(entry => entry.startsWith('GET 200 ') && entry.includes('/mutation-snapshot?profile=agent-a'))).toBe(true)
    expect(remoteMutationUrls.some(entry => entry.startsWith('PATCH 200 '))).toBe(true)

    // Confirm zero requests ever hit Hub's local gateway with `Profile 'agent-a' does not exist`.
    expect(localMissingProfileErrors).toEqual([])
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
