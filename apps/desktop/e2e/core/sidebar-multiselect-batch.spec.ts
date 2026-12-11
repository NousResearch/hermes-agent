/**
 * Sidebar row multi-select (⇧ / ⌘⌃) + batch verbs in the row context menu,
 * in BOTH shells — the redesign (portal) sidebar and the classic sidebar.
 *
 * Real app, real local backend, model never called: the sandbox is seeded
 * with four durable sessions and the whole flow is pointer gestures against
 * the sidebar DOM contract:
 *   - rows carry `data-session-row`, multi-selected rows carry `data-multi-selected`
 *   - the bulk bar reads "N selected" (rendered for >1 row only)
 *   - right-clicking a selected row offers `Archive (N)` / `Delete (N)` with
 *     the count; outside a selection the menu stays the plain single-row menu
 *   - batch Archive removes exactly the selected rows; batch Delete asks for
 *     confirmation against "N selected" before removing them.
 */

import { spawnSync } from 'node:child_process'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { CLASSIC_SHELL, DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import {
  coreAppEnv,
  type CoreSandbox,
  createCoreSandbox,
  launchCoreApp,
  REPO_ROOT,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { type ScriptedProvider, startScriptedProvider } from './provider'

const SESSIONS = [
  { id: 'msel-alpha', title: 'alpha one multiselect probe' },
  { id: 'msel-bravo', title: 'bravo two multiselect probe' },
  { id: 'msel-charlie', title: 'charlie three multiselect probe' },
  { id: 'msel-delta', title: 'delta four multiselect probe' }
]

/** Write one durable session into the sandbox home through the storage interface. */
function seedSession(sandbox: CoreSandbox, sessionId: string, title: string): void {
  const script = [
    'import sys',
    'from pathlib import Path',
    'from persistence.conversation.messages import NewMessage',
    'from persistence.conversation.sessions import NewSession',
    'from persistence_assembly import open_persistence, profile_scope',
    'home, sid, title = sys.argv[1:4]',
    'with open_persistence(profile_scope(home=Path(home))) as store:',
    "    store.sessions.create(NewSession(sid, source='cli'))",
    "    store.messages.append(sid, NewMessage(role='user', content=title))",
    "    store.messages.append(sid, NewMessage(role='assistant', content='ack ' + title))"
  ].join('\n')

  const python = process.env.HERMES_E2E_PYTHON || path.join(REPO_ROOT, '.venv', 'bin', 'python')
  const result = spawnSync(python, ['-c', script, sandbox.hermesHome, sessionId, title], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: coreAppEnv(sandbox)
  })

  if (result.status !== 0) {
    throw new Error(`seeding ${sessionId} failed:\n${result.stderr}`)
  }
}

interface Shell {
  app: Awaited<ReturnType<typeof launchCoreApp>>['app']
  page: Page
  provider: ScriptedProvider
  sandbox: CoreSandbox
}

async function bootShell(label: string, shellPrefs: Record<string, string>): Promise<Shell> {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox(label)
  writeProviderHome(sandbox.hermesHome, provider.url)
  seedUiPreferences(sandbox.hermesHome, { ...DISCOVERY_SPLASHES_SEEN, ...shellPrefs })

  for (const { id, title } of SESSIONS) {
    seedSession(sandbox, id, title)
  }

  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
  await waitForInteractive(app, page)

  return { app, page, provider, sandbox }
}

async function closeShell(shell: Shell): Promise<void> {
  await shell.app.close().catch(() => undefined)
  await shell.provider.close()
  shell.sandbox.cleanup()
}

const row = (page: Page, title: string) => page.locator('[data-session-row]', { hasText: title })
const bulkBar = (page: Page, count: number) => page.getByText(`${count} selected`)

/** The shared gesture choreography. The sidebar orders rows by recency, which
 *  need not match seeding order — take the first two LIVE rows as the pair. */
async function selectFirstTwoByShift(page: Page): Promise<{ first: string; second: string }> {
  const order: string[] = await page.evaluate(() =>
    [...document.querySelectorAll('[data-session-row]')].map(r => r.textContent ?? '')
  )
  const titles = order
    .map(t => SESSIONS.find(s => t.includes(s.title))?.title)
    .filter((t): t is string => Boolean(t))

  const [first, second] = [titles[0], titles[1]]

  // Plain click anchors the first row (and opens its chat); ⇧ extends to its
  // DOM neighbour: exactly two rows selected.
  await row(page, first).click()
  await row(page, second).click({ modifiers: ['Shift'] })
  await expect(bulkBar(page, 2)).toBeVisible()

  return { first, second }
}

/** ⇧ range-select → right-click → Archive (N) archives exactly both rows. */
async function shiftRangeThenBatchArchive(page: Page): Promise<string[]> {
  const { first, second } = await selectFirstTwoByShift(page)

  // Right-click on a selected row: the menu offers the batch verbs with the
  // count. (No Escape before the verb: Escape also drops the selection.)
  await row(page, second).click({ button: 'right' })
  await expect(page.getByRole('menuitem', { name: 'Archive (2)', exact: true })).toBeVisible()
  await expect(page.getByRole('menuitem', { name: 'Delete (2)', exact: true })).toBeVisible()

  // Batch archive dispatches one archive per selected row and clears the bar.
  await page.getByRole('menuitem', { name: 'Archive (2)', exact: true }).click()
  await expect(row(page, first)).toHaveCount(0)
  await expect(row(page, second)).toHaveCount(0)
  await expect(bulkBar(page, 2)).toHaveCount(0)

  return [first, second]
}

/** ⌘⌃ toggles rows in and out; the bar only renders for more than one row. */
async function toggleTogglesSelection(page: Page, survivors: string[]): Promise<void> {
  const [one, other] = survivors

  await row(page, one).click({ modifiers: ['ControlOrMeta'] })
  await expect(bulkBar(page, 2)).toHaveCount(0)
  await row(page, other).click({ modifiers: ['ControlOrMeta'] })
  await expect(bulkBar(page, 2)).toBeVisible()

  // A lone selected row (batch mode needs >1) keeps the plain single-row menu.
  await row(page, other).click({ modifiers: ['ControlOrMeta'] })
  await expect(bulkBar(page, 2)).toHaveCount(0)
  await row(page, one).click({ button: 'right' })
  await expect(page.getByRole('menuitem', { name: 'Archive', exact: true })).toBeVisible()
  await page.keyboard.press('Escape')

  await row(page, one).click({ modifiers: ['ControlOrMeta'] })
  await expect(bulkBar(page, 2)).toHaveCount(0)
}

/** The surviving pair, batch-confirmed out through Delete (N). */
async function batchDeleteClearsBoth(page: Page, survivors: string[]): Promise<void> {
  const [one, other] = survivors

  await row(page, one).click({ modifiers: ['ControlOrMeta'] })
  await row(page, other).click({ modifiers: ['ControlOrMeta'] })
  await expect(bulkBar(page, 2)).toBeVisible()
  await row(page, one).click({ button: 'right' })
  await page.getByRole('menuitem', { name: 'Delete (2)', exact: true }).click()

  const confirm = page.getByRole('dialog')

  await expect(confirm).toBeVisible()
  await expect(confirm.getByText('2 selected')).toBeVisible()
  await confirm.getByRole('button', { name: 'Delete', exact: true }).click()
  await expect(row(page, one)).toHaveCount(0)
  await expect(row(page, other)).toHaveCount(0)
  await expect(bulkBar(page, 2)).toHaveCount(0)
}

/** One shell, the full journey; the archived pair returns the survivor titles. */
async function runShellJourney(page: Page): Promise<void> {
  const archived = await shiftRangeThenBatchArchive(page)
  const survivors = SESSIONS.map(s => s.title).filter(t => !archived.includes(t))

  expect(survivors).toHaveLength(2)
  await toggleTogglesSelection(page, survivors)

  // Single-row verbs still work on the survivors: Pin from the menu, then the
  // menu offers Unpin for the pinned row.
  const [pinRow] = survivors

  await row(page, pinRow).click({ button: 'right' })
  await expect(page.getByRole('menuitem', { name: 'Pin', exact: true })).toBeVisible()
  await page.getByRole('menuitem', { name: 'Pin', exact: true }).click()
  await row(page, pinRow).click({ button: 'right' })
  await expect(page.getByRole('menuitem', { name: 'Unpin', exact: true })).toBeVisible()
  await page.keyboard.press('Escape')

  await batchDeleteClearsBoth(page, survivors)
}

for (const variant of ['redesign', 'classic'] as const) {
  test(`sidebar multi-select and batch verbs — ${variant} shell`, async () => {
    test.setTimeout(240_000)
    const prefs = variant === 'classic' ? CLASSIC_SHELL : { 'hermes.desktop.agentShell.v1': 'true' }
    const opened = await bootShell(`msel-${variant}`, prefs)

    try {
      for (const { title } of SESSIONS) {
        await expect(row(opened.page, title)).toBeVisible()
      }

      await runShellJourney(opened.page)
    } finally {
      await closeShell(opened)
    }
  })
}
