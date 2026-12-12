/**
 * A remote URL gateway as the PRIMARY, with This device as a secondary: the
 * shape of a laptop whose Desktop points at a home server. Both machines have
 * chats. Opening (or starting) a chat on the primary pins the window there,
 * and the sidebar must keep listing This device's chats.
 *
 * The URL primary is served by the primary backend itself, so it is never a
 * pooled registry source. A window pinned to it used to skip the all-gateways
 * aggregate, read the primary alone, and report every gateway covered, so the
 * renderer dropped This device's chats (all but open, pinned or busy ones) on
 * every refresh and every reload until a This-device chat was opened again.
 *
 * The probe reads the sidebar through the same IPC call the renderer makes,
 * pinned to each gateway; the rows assert what the user sees. Only the LLM is
 * faked.
 */

import { spawnSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import {
  coreAppEnv,
  type CoreSandbox,
  createCoreSandbox,
  launchCoreApp,
  recordWebSockets,
  REPO_ROOT,
  send,
  storedSessionForMarker,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'
import { startRemoteBackend } from './remote-helpers'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

const PRIMARY_ID = 'studio'
const LOCAL_TITLE = `Laptop chat ${nonce}`
const PRIMARY_TITLE = `Studio chat ${nonce}`
const LOCAL_ID = `laptop-${nonce}`
const PRIMARY_SEED_ID = `studio-${nonce}`
const U1 = `U1-${nonce}`
const A1 = `A1-${nonce}`
const SIDEBAR =
  '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50&cron_limit=50&messaging_limit=100' +
  '&recents_exclude=acp%2Ccron%2Ckanban%2Coneshot%2Csubagent%2Ctool'

/** One finished chat in `sandbox`'s default profile, written the way the session store writes it. */
function seedChat(sandbox: CoreSandbox, id: string, title: string): void {
  const script = `
import os, sqlite3, time
from pathlib import Path
from gateway.owner_identity import host_owner_subject
from hermes_state import SessionDB

home = Path(os.environ["HERMES_HOME"])
SessionDB(home / "state.db").close()
conn = sqlite3.connect(str(home / "state.db"))
try:
    ts = time.time() - 60
    conn.execute(
        "INSERT INTO sessions (id, source, user_id, model, started_at, last_activity_at, title, "
        "message_count, tool_call_count, input_tokens, output_tokens, pinned, archived) "
        "VALUES (?, 'desktop', ?, 'mock-model', ?, ?, ?, 2, 0, 10, 5, 0, 0)",
        (os.environ["SEED_ID"], host_owner_subject(), ts, ts, os.environ["SEED_TITLE"]),
    )
    conn.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', 'hello', ?)",
                 (os.environ["SEED_ID"], ts))
    conn.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'assistant', 'hi', ?)",
                 (os.environ["SEED_ID"], ts + 1))
    conn.commit()
finally:
    conn.close()
`
  const result = spawnSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', script], {
    cwd: REPO_ROOT,
    env: { ...coreAppEnv(sandbox), SEED_ID: id, SEED_TITLE: title },
    encoding: 'utf8',
    timeout: 120_000
  })

  expect(result.status, `${result.stdout}${result.stderr}`).toBe(0)
}

/** The registry the user saved: the remote gateway is primary, This device is kept beside it. */
function writePrimaryRemote(userDataDir: string, url: string, token: string): void {
  const remote = { url, authMode: 'token', token: { encoding: 'plain', value: token } }

  fs.writeFileSync(path.join(userDataDir, 'connection.json'), JSON.stringify({ mode: 'remote', remote }), {
    mode: 0o600
  })
  fs.writeFileSync(
    path.join(userDataDir, 'connections.json'),
    JSON.stringify({
      version: 2,
      primary: PRIMARY_ID,
      launchMode: 'primary',
      lastUsed: PRIMARY_ID,
      connections: [
        { id: 'local', kind: 'local', label: 'This device' },
        { id: PRIMARY_ID, kind: 'remote', label: 'Studio', ...remote }
      ]
    }),
    { mode: 0o600 }
  )
}

interface ProbeRow {
  connection_id?: string
  id: string
}

/** The sidebar answer Electron gives a window pinned to `connectionId` (the renderer's own IPC call). */
async function probeSidebar(page: Page, connectionId: string) {
  const answer = await page.evaluate(
    async ({ path, connectionId }) =>
      (window as any).hermesDesktop.api({ path, connectionId, profile: 'default', timeoutMs: 60_000 }),
    { path: SIDEBAR, connectionId }
  )

  const rows: ProbeRow[] = answer?.recents?.sessions ?? []

  return {
    ids: rows.map(row => row.id),
    owners: Object.fromEntries(rows.map(row => [row.id, row.connection_id ?? ''])),
    uncovered: (answer?.recents?.uncovered_connections ?? null) as null | string[]
  }
}

function sidebarRow(page: Page, text: string) {
  return page.locator('[data-session-key]').filter({ hasText: text, visible: true }).first()
}

test("a window on a remote primary keeps This device's chats in the sidebar", async () => {
  const provider = await startScriptedProvider()
  const primaryBox = createCoreSandbox('rprim')
  const clientBox = createCoreSandbox('rpcli')
  writeProviderHome(primaryBox.hermesHome, provider.url)
  writeProviderHome(clientBox.hermesHome, provider.url)
  seedChat(primaryBox, PRIMARY_SEED_ID, PRIMARY_TITLE)
  seedChat(clientBox, LOCAL_ID, LOCAL_TITLE)
  const primary = await startRemoteBackend(primaryBox)
  writePrimaryRemote(clientBox.userDataDir, primary.url, primary.token)
  const { app, page } = await launchCoreApp(coreAppEnv(clientBox))
  const ws = recordWebSockets(page)

  try {
    await waitForInteractive(app, page)

    await test.step('This device answers once its gateway is connected beside the primary', async () => {
      await expect
        .poll(async () => (await probeSidebar(page, 'local')).ids.includes(LOCAL_ID), {
          timeout: 120_000,
          message: 'a This-device pinned read lists the laptop chat'
        })
        .toBe(true)
    })

    await test.step('a chat on the primary pins the window there', async () => {
      provider.script(U1, [{ text: [`${A1} `, 'from ', 'studio'] }])
      await send(page, `${U1} hi studio`, 'Enter', ws)
      await expect
        .poll(() => storedSessionForMarker(primaryBox, 'default', U1), { message: 'the turn ran on the primary' })
        .not.toBeNull()
      expect(storedSessionForMarker(clientBox, 'default', U1), 'never on This device').toBeNull()
      await expect(page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()).toContainText(
        A1
      )
    })

    await test.step("pinned to the primary, the sidebar answer still carries This device's chats", async () => {
      const pinned = await probeSidebar(page, PRIMARY_ID)
      expect(pinned.ids, 'the primary chat').toContain(PRIMARY_SEED_ID)
      expect(pinned.ids, 'the laptop chat, read from This device').toContain(LOCAL_ID)
      expect(pinned.owners[LOCAL_ID], 'tagged with its own machine').toBe('local')
      expect(pinned.owners[PRIMARY_SEED_ID] ?? '', 'never tagged as This device').not.toBe('local')
    })

    await test.step('the sidebar shows both machines after the pinned refresh and after a reload', async () => {
      await expect(sidebarRow(page, PRIMARY_TITLE)).toBeVisible({ timeout: 60_000 })
      await expect(sidebarRow(page, LOCAL_TITLE)).toBeVisible({ timeout: 60_000 })
      await page.reload()
      await waitForInteractive(app, page)
      await expect(sidebarRow(page, PRIMARY_TITLE)).toBeVisible({ timeout: 60_000 })
      await expect(sidebarRow(page, LOCAL_TITLE)).toBeVisible({ timeout: 60_000 })
    })
  } finally {
    await app.close().catch(() => undefined)
    await primary.kill()
    await provider.close()
    clientBox.cleanup()
    primaryBox.cleanup()
  }
})
