import * as fs from 'node:fs'
import * as path from 'node:path'

import { type Browser, expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, type CoreSandbox, webappLaunchLink, withWebapp, writeProviderHome } from './harness'

const AGENT = 'ops-bot'
const HIDDEN = 'hermes.desktop.hiddenSidebarAgents.v1'
const JOINED = 'hermes:ui-preferences:generation'
const LIST = JSON.stringify([`[null,"${AGENT}"]`])

const nameOf = (page: Page) => page.locator('.portal-agent-name', { hasText: new RegExp(`^${AGENT}$`) })
const listedRow = (page: Page) => page.locator('[data-slot="agent-group"]', { has: nameOf(page) })
const hiddenDrawer = (page: Page) => page.getByRole('button', { name: /^Hidden agents/ })

async function openBrowser(sandbox: CoreSandbox, browser: Browser, storage: Record<string, string> = {}) {
  const context = await browser.newContext({ reducedMotion: 'reduce', viewport: { height: 860, width: 1280 } })

  await context.addInitScript(entries => {
    if (!sessionStorage.getItem('e2e-seeded')) {
      sessionStorage.setItem('e2e-seeded', '1')
      Object.entries(entries).forEach(([key, value]) => localStorage.setItem(key, value))
    }
  }, storage)

  const page = await context.newPage()
  await page.goto(webappLaunchLink(sandbox))
  await expect(composer(page)).toBeVisible({ timeout: 120_000 })

  return { context, page }
}

test('agents hidden before the list was shared stay hidden after the update and in a new browser', async () => {
  await withWebapp('hidden-agents-shared', async (sandbox, provider, browser) => {
    writeProviderHome(path.join(sandbox.hermesHome, 'profiles', AGENT), provider.url)
    seedUiPreferences(sandbox.hermesHome, DISCOVERY_SPLASHES_SEEN)
    const file = path.join(sandbox.hermesHome, 'ui-preferences.json')
    const store = () =>
      JSON.parse(fs.readFileSync(file, 'utf8')) as { generation: string; values: Record<string, string> }

    // This browser joined the machine's store on an earlier release, with its own hidden list.
    const updated = await openBrowser(sandbox, browser, { [HIDDEN]: LIST, [JOINED]: store().generation })
    await expect(hiddenDrawer(updated.page)).toBeVisible({ timeout: 60_000 })
    await expect(listedRow(updated.page)).toHaveCount(0)
    await expect.poll(() => store().values[HIDDEN], { timeout: 15_000 }).toBe(LIST)

    const fresh = await openBrowser(sandbox, browser)
    await expect(hiddenDrawer(fresh.page)).toBeVisible({ timeout: 60_000 })
    await expect(listedRow(fresh.page)).toHaveCount(0)

    await updated.context.close()
    await fresh.context.close()
  })
})
