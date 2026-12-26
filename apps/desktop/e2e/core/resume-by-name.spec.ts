/**
 * `/resume <chat name>` opens the chat it found (#175892).
 *
 * Selecting a chat does not move the route, and the route hook then resumes the chat the route still
 * names. Only the running app shows which chat is left on screen.
 */

import { type ElectronApplication, expect, type Page, test } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  currentSessionId,
  launchCoreApp,
  recordWebSockets,
  send,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

const FIRST = 'U1-resumename'
const SECOND = 'U2-resumename'

const tile = (page: Page) => page.locator('[data-tree-tab^="session-tile:"]').filter({ visible: true })

const tab = (page: Page, marker: string) =>
  page.locator('[data-tree-tab]').filter({ hasText: marker }).filter({ visible: true }).first()

const thread = (page: Page) => page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()

/** Runs `body` with FIRST answered in the main tab; `say` sends a scripted message from the chat in front. */
async function withFirstChat(
  label: string,
  body: (page: Page, say: (marker: string) => Promise<void>, app: ElectronApplication) => Promise<void>
) {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox(label)
  writeProviderHome(sandbox.hermesHome, provider.url)
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
  const ws = recordWebSockets(page)

  const say = async (marker: string) => {
    provider.script(marker, [{ text: [`reply to ${marker}`] }])
    await send(page, `${marker} hello`, 'Enter', ws)
    await expect(thread(page)).toContainText(`reply to ${marker}`)
  }

  try {
    await waitForInteractive(app, page)
    await say(FIRST)
    await body(page, say, app)
  } finally {
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
}

/** Leaves FIRST in the sidebar and answers SECOND in the main tab. */
async function openSecondChat(page: Page, say: (marker: string) => Promise<void>) {
  await page.evaluate(() => {
    window.location.hash = '#/'
  })
  await expect.poll(() => currentSessionId(page)).toBe('')
  await say(SECOND)
}

test('/resume with a name opens that chat, and an id nobody has leaves the chat alone', async () => {
  await withFirstChat('resume-name', async (page, say) => {
    const first = await currentSessionId(page)
    await openSecondChat(page, say)

    await send(page, `/resume ${FIRST}`)
    await expect.poll(() => currentSessionId(page)).toBe(first)
    await expect(thread(page)).toContainText(`reply to ${FIRST}`)

    await send(page, '/resume 20200101_000000_abcdef')
    await expect(page.getByText('Resume failed').first()).toBeVisible()
    expect(await currentSessionId(page)).toBe(first)
    await expect(thread(page)).toContainText(`reply to ${FIRST}`)
  })
})

test('/resume with the name of a chat open in another tab brings that tab forward', async () => {
  await withFirstChat('resume-tab', async (page, say) => {
    await openSecondChat(page, say)
    await page
      .locator('.portal-session-row', { hasText: FIRST })
      .first()
      .click({ modifiers: ['ControlOrMeta'] })
    await expect(tile(page)).toHaveCount(1)

    // From the main tab to the other one.
    await tab(page, SECOND).click()
    await expect(thread(page)).toContainText(`reply to ${SECOND}`)
    await send(page, `/resume ${FIRST}`)
    await expect(thread(page)).toContainText(`reply to ${FIRST}`)
    await expect(tile(page)).toHaveCount(1)

    // And from there back to the main tab.
    await send(page, `/resume ${SECOND}`)
    await expect(thread(page)).toContainText(`reply to ${SECOND}`)
    await expect(tile(page)).toHaveCount(1)
  })
})

test("the popped-out pet's mail icon opens the latest chat", async () => {
  await withFirstChat('resume-pet', async (page, say, app) => {
    const first = await currentSessionId(page)
    await openSecondChat(page, say)
    const second = await currentSessionId(page)

    await page.locator('.portal-session-row', { hasText: FIRST }).first().click()
    await expect.poll(() => currentSessionId(page)).toBe(first)
    await expect(thread(page)).toContainText(`reply to ${FIRST}`)

    // What the main process forwards when the icon is clicked in the pet's own window.
    await app.evaluate(({ BrowserWindow }) =>
      BrowserWindow.getAllWindows()[0]!.webContents.send('hermes:pet-overlay:control', { type: 'open-app' })
    )

    await expect.poll(() => currentSessionId(page)).toBe(second)
    await expect(thread(page)).toContainText(`reply to ${SECOND}`)
  })
})
