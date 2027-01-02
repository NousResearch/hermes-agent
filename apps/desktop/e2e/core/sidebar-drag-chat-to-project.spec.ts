/** Dragging a chat onto a project in the redesigned sidebar files it there (#169324, #173153). */
import { execFileSync } from 'node:child_process'

import { expect, type Locator, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import {
  coreAppEnv,
  createCoreSandbox,
  launchCoreApp,
  REPO_ROOT,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

type Sandbox = Parameters<typeof coreAppEnv>[0]

function python(sandbox: Sandbox, script: string): string {
  return execFileSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', script], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: coreAppEnv(sandbox),
    timeout: 60_000
  }).trim()
}

const seed = (sandbox: Sandbox) =>
  python(
    sandbox,
    `
import os
from pathlib import Path
from gateway.owner_identity import host_owner_subject
from hermes_cli import projects_db as pdb
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope

home = Path(os.environ["HERMES_HOME"])
with pdb.connect_closing() as conn:
    for name in ("Website", "Taxes"):
        pdb.create_project(conn, name=name)
with open_persistence(profile_scope(home=home)) as db:
    for i in range(1, 6):
        sid = SessionId(f"e2e-file-{i}")
        db.sessions.create(NewSession(session_id=sid, source="desktop", model="mock-model",
                                      user_id=host_owner_subject(), profile_name="default"))
        db.sessions.set_title(sid, f"Chat {i}")
        db.messages.append_batch(sid, [
            NewMessage.from_live({"role": "user", "content": f"hello {i}"}),
            NewMessage.from_live({"role": "assistant", "content": f"reply {i}"}),
        ])
    db.sessions.set_pinned(SessionId("e2e-file-5"), True)
`
  )

const storedProjectOf = (sandbox: Sandbox, id: string) =>
  python(
    sandbox,
    `
import os
from pathlib import Path
from hermes_cli import projects_db as pdb
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence_reader

# Electron owns the store by now, so only read it.
with open_persistence_reader(Path(os.environ["HERMES_HOME"]), patience_s=5) as db:
    filed = db.sessions.get(SessionId("${id}")).project_id
with pdb.connect_closing() as conn:
    print({p.id: p.name for p in pdb.list_projects(conn)}.get(filed, filed))
`
  )

const center = async (target: Locator) => {
  const box = (await target.boundingBox())!

  return { x: box.x + box.width / 2, y: box.y + box.height / 2 }
}

/** Carry `row` over `target` and stop there, still holding it. */
async function carry(page: Page, row: Locator, target: Locator) {
  const from = await center(row)
  const to = await center(target)
  await page.mouse.move(from.x, from.y)
  await page.mouse.down()
  await page.mouse.move(to.x, to.y, { steps: 12 })
}

test('a chat dropped on a project is filed there, once, and nothing else changes', async () => {
  test.setTimeout(180_000)

  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('drag-chat-to-project')
  writeProviderHome(sandbox.hermesHome, provider.url)
  seed(sandbox)
  seedUiPreferences(sandbox.hermesHome, DISCOVERY_SPLASHES_SEEN, { overwrite: true })
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))

  try {
    await waitForInteractive(app, page)

    const project = (name: string) => page.locator('[data-slot="portal-project-group"]', { hasText: name })
    const pinned = page.locator('[data-slot="pinned-section"] .portal-session-row')
    const loose = page.locator('.portal-agent-sessions .portal-session-row:not([data-provisional="true"])')
    const row = (title: string) => loose.filter({ hasText: title })
    await expect(project('Website')).toBeVisible({ timeout: 30_000 })
    await expect(loose).toHaveCount(4)
    const order = await loose.allInnerTexts()

    // Esc puts the chat back.
    await carry(page, row('Chat 2'), project('Website'))
    await expect(project('Website')).toHaveAttribute('data-session-drop-hover', 'true')
    await page.keyboard.press('Escape')
    await page.mouse.up()
    await expect(project('Website')).not.toHaveAttribute('data-session-drop-hover', 'true')
    expect(await loose.allInnerTexts()).toEqual(order)

    // A loose chat, onto a closed project: filed there, the project stays closed.
    await carry(page, row('Chat 2'), project('Website'))
    await page.mouse.up()
    await expect(page.getByText('Moved to Website.')).toBeVisible()
    await expect(row('Chat 2')).toHaveCount(0)
    await expect(loose).toHaveCount(3)
    await expect(project('Website')).not.toHaveAttribute('data-open', 'true')

    // The toast's Undo takes it back out. The toast comes once the move is saved and is soon gone, so
    // read the store after the click.
    await page.getByRole('button', { name: 'Undo' }).click()
    await expect(row('Chat 2')).toHaveCount(1)
    await expect.poll(() => storedProjectOf(sandbox, 'e2e-file-2')).toBe('None')

    // A pinned chat is filed and stays pinned, though the section under it is where a pin comes off.
    await carry(page, pinned.filter({ hasText: 'Chat 5' }), project('Taxes'))
    await page.mouse.up()
    await expect(page.getByText('Moved to Taxes.')).toBeVisible()
    await expect.poll(() => storedProjectOf(sandbox, 'e2e-file-5')).toBe('Taxes')
    await expect(pinned).toHaveCount(1)

    // Dropped there again, it has nowhere to go: it keeps its pin.
    await carry(page, pinned.filter({ hasText: 'Chat 5' }), project('Taxes'))
    await expect(page.locator('[data-session-drop-hover="true"]')).toHaveCount(0)
    await page.mouse.up()
    // dnd-kit ignores clicks for 50 ms after a drag, and a dropped pin would take a moment to show.
    await page.waitForTimeout(250)
    await expect(pinned).toHaveCount(1)

    // An open project takes a chat anywhere in its group, not only on its header.
    await project('Taxes').locator('.portal-project-row').click()
    const inside = project('Taxes').locator('.portal-project-chats')
    await expect(inside).toBeVisible()
    await carry(page, row('Chat 3'), inside)
    await page.mouse.up()
    await expect(inside.locator('.portal-session-row', { hasText: 'Chat 3' })).toBeVisible()
    await expect.poll(() => storedProjectOf(sandbox, 'e2e-file-3')).toBe('Taxes')

    // A row inside a project has no list reorder of its own, and Undo returns it there, not to the loose list.
    await carry(page, inside.locator('.portal-session-row', { hasText: 'Chat 3' }), project('Website'))
    await page.mouse.up()
    // Older toasts keep their Undo while they stack under this one.
    const toast = page.getByRole('status').filter({ hasText: 'Moved to Website.' })
    await expect(toast).toBeVisible()
    await expect(row('Chat 3')).toHaveCount(0)
    await toast.getByRole('button', { name: 'Undo' }).click()
    await expect(inside.locator('.portal-session-row', { hasText: 'Chat 3' })).toBeVisible()
    await expect(row('Chat 3')).toHaveCount(1)
    await expect.poll(() => storedProjectOf(sandbox, 'e2e-file-3')).toBe('Taxes')
  } finally {
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})
