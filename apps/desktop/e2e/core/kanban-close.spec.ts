import { type ElectronApplication, expect, type Page, test } from '@playwright/test'

import { CLASSIC_SHELL } from '../ui-preferences-seed'

import {
  composer,
  coreAppEnv,
  type CoreSandbox,
  createCoreSandbox,
  launchCoreApp,
  recordWebSockets,
  send,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { gate, type ScriptedProvider, startScriptedProvider } from './provider'

let app: ElectronApplication
let page: Page
let provider: ScriptedProvider
let sandbox: CoreSandbox
const held = gate()
const FIRST_MARKER = 'U1-kanbanclose'
const HELD_MARKER = 'U2-kanbanclose'
const FIRST_REPLY = 'The conversation is ready.'
const HELD_REPLY = 'The turn kept running.'

test.beforeAll(async () => {
  provider = await startScriptedProvider()
  provider.script(FIRST_MARKER, [{ text: [FIRST_REPLY] }])
  provider.script(HELD_MARKER, [{ text: [HELD_REPLY], holdBeforeFinish: held }])
  sandbox = createCoreSandbox('kanban-close')
  writeProviderHome(
    sandbox.hermesHome,
    provider.url,
    'display:\n  language: en\nplatform_toolsets:\n  cli: [terminal]\nagent:\n  coding_context: off\nsecurity:\n  allow_lazy_installs: false'
  )
  const launched = await launchCoreApp(coreAppEnv(sandbox))
  app = launched.app
  page = launched.page
  await waitForInteractive(app, page, 120_000)
  // Enable the bundled UI in the isolated Electron profile, as Settings does.
  await page.evaluate(() => {
    localStorage.setItem('hermes.desktop.pluginDecisions.v2', JSON.stringify({ kanban: true }))
  })
  await page.reload()
  await waitForInteractive(app, page, 120_000)
})

test.afterAll(async () => {
  held.open()
  await app?.close().catch(() => undefined)
  await provider?.close()
  sandbox?.cleanup()
})

test('returns to the same chat and gives nested controls the first Escape', async ({}, testInfo) => {
  const ws = recordWebSockets(page)
  const closeButton = page.getByRole('banner').getByRole('button', { name: 'Close', exact: true })
  const input = composer(page)
  await send(page, `${FIRST_MARKER} Keep this conversation while inspecting Kanban.`, 'Enter', ws)
  await expect(page.getByText(FIRST_REPLY, { exact: true })).toBeVisible({ timeout: 60_000 })
  const previousUrl = page.url()

  const openBoard = async () => {
    await page.getByRole('button', { name: 'Kanban', exact: true }).click()
    await expect(page.getByRole('heading', { name: 'Kanban', exact: true })).toBeVisible()
    await expect(page).toHaveURL(/#\/kanban$/)
  }

  await openBoard()
  await closeButton.click()
  await expect(page).toHaveURL(previousUrl)
  await expect(page.getByText(FIRST_REPLY, { exact: true })).toBeVisible()

  await openBoard()
  await page.keyboard.press('Escape')
  await expect(page).toHaveURL(previousUrl)

  await page.keyboard.press('ControlOrMeta+k')
  await page.getByRole('combobox').fill('Kanban: Open board')
  await expect(page.getByRole('option', { name: 'Kanban: Open board', exact: true, selected: true })).toBeVisible()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await expect(page).toHaveURL(/#\/kanban$/)
  await page.keyboard.press('Escape')
  await expect(page).toHaveURL(previousUrl)

  await openBoard()
  await page.getByRole('button', { name: 'New task', exact: true }).first().click()
  await expect(page.getByRole('dialog')).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await expect(page).toHaveURL(/#\/kanban$/)

  const search = page.getByRole('textbox', { name: 'Filter cards…' })
  await search.click()
  await page.keyboard.press('Escape')
  await expect(page).toHaveURL(/#\/kanban$/)
  await page.getByRole('heading', { name: 'Kanban', exact: true }).click()
  await page.keyboard.press('Escape')
  await expect(page).toHaveURL(previousUrl)

  await openBoard()
  await page.getByRole('button', { name: 'New task', exact: true }).first().click()
  const newTask = page.getByRole('dialog')
  await newTask.getByPlaceholder('Rough idea — a specifier will flesh it out').fill('A parked task')
  await newTask.getByRole('combobox').nth(1).click()
  await page.getByRole('option', { name: "unassigned (parked — won't run)", exact: true }).click()
  await newTask.getByRole('button', { name: 'Create task', exact: true }).click()
  await expect(newTask).toHaveCount(0)
  const card = page.getByText('A parked task', { exact: true })
  await card.click({ modifiers: ['ControlOrMeta'] })
  await expect(page.getByRole('button', { name: 'Clear selection (Esc)' })).toBeVisible()
  await card.click()
  await expect(page.getByRole('heading', { name: 'A parked task' })).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('heading', { name: 'A parked task' })).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Clear selection (Esc)' })).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('button', { name: 'Clear selection (Esc)' })).toHaveCount(0)
  await expect(page).toHaveURL(/#\/kanban$/)
  await card.click({ button: 'right' })
  await expect(page.getByRole('menu')).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('menu')).toHaveCount(0)
  await expect(page).toHaveURL(/#\/kanban$/)
  await card.click({ button: 'right' })
  await page.getByRole('menuitem', { name: 'Move to Ready', exact: true }).click()
  await page.getByRole('heading', { name: 'Kanban', exact: true }).click()
  await page.keyboard.press('Escape')
  await expect(page).toHaveURL(previousUrl)

  // The live counter is a third entry point into the same route.
  const statusbar = page.locator('[data-slot="portal-status-bar"]')
  await statusbar.getByRole('button', { name: '1', exact: true }).click()
  await expect(page).toHaveURL(/#\/kanban$/)
  await closeButton.click()
  await expect(page).toHaveURL(previousUrl)

  // Closing the board must not also stop the conversation behind it.
  await send(page, `${HELD_MARKER} Keep running while I inspect the board.`, 'Enter', ws)
  await provider.streamStarted(HELD_MARKER)
  await openBoard()
  await page.keyboard.press('Escape')
  await expect(page).toHaveURL(previousUrl)
  await expect(page.locator('[data-slot="composer-root"] button[aria-label="Stop"]')).toBeVisible()
  held.open()
  await expect(page.getByText(HELD_REPLY, { exact: true })).toBeVisible()
  await expect(page.locator('[data-slot="composer-root"] button[aria-label="Stop"]')).toHaveCount(0)

  await openBoard()
  await page.screenshot({ path: testInfo.outputPath('kanban-close.png') })
  await closeButton.click()
  await expect(page).toHaveURL(previousUrl)
  await page.screenshot({ path: testInfo.outputPath('returned-conversation.png') })

  // Classic exposes the Settings Close button and the split menu for contributed pages.
  await page.evaluate(values => {
    const { hermesDesktop } = window as unknown as {
      hermesDesktop: { uiPreferences: { write: (patch: { values: Record<string, string> }) => Promise<unknown> } }
    }

    return hermesDesktop.uiPreferences.write({ values })
  }, CLASSIC_SHELL)
  await page.reload()
  await waitForInteractive(app, page, 120_000)
  await expect(page.locator('html')).not.toHaveAttribute('data-shell', /.*/)
  await expect(page).toHaveURL(previousUrl)
  await expect(page.getByText(FIRST_REPLY, { exact: true })).toBeVisible()

  await openBoard()
  await page.keyboard.press('ControlOrMeta+Comma')
  await expect(page).toHaveURL(/#\/settings/)
  const settings = page.locator('[data-overlay-surface]')
  await settings.getByRole('button', { name: 'Close settings', exact: true }).click()
  await expect(page).toHaveURL(/#\/kanban$/)
  await closeButton.click()
  await expect(page).toHaveURL(previousUrl)

  // A route tile shares the board component but owns a different close action.
  const openSplitBoard = async () => {
    await page.getByRole('button', { name: 'Kanban', exact: true }).click({ button: 'right' })
    await page.getByRole('menuitem', { name: 'Open in split' }).hover()
    await page.getByRole('menuitem', { name: 'Right', exact: true }).click()
    await expect(page.getByRole('heading', { name: 'Kanban', exact: true })).toBeVisible()
    await expect(page).toHaveURL(previousUrl)
  }

  await openSplitBoard()
  await input.click()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('heading', { name: 'Kanban', exact: true })).toBeVisible()
  await closeButton.click()
  await expect(page.getByRole('heading', { name: 'Kanban', exact: true })).toHaveCount(0)
  await expect(page.getByText(FIRST_REPLY, { exact: true })).toBeVisible()
  await openSplitBoard()
  // The sidebar menu can restore focus to its trigger. Target this pane
  // explicitly; Escape in the chat above must leave the board alone.
  await page.getByRole('heading', { name: 'Kanban', exact: true }).click()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('heading', { name: 'Kanban', exact: true })).toHaveCount(0)
  await expect(page).toHaveURL(previousUrl)
})
