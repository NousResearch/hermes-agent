/**
 * HADESK-420 / #164243 & HADESK-380 / #164498: Hermes Market → Skills detail
 * dialog exposes a real working lock/unlock toggle (no inert lock glyph beside
 * Close) and opens the SKILL.md editor visibly inside the dialog viewport on
 * Edit click, even for a 250-line skill, across Dark/Light themes, Layer 2
 * Agent Settings → Skills (switch list + "Find more" into agent-scoped Market),
 * and Classic two-pane list layout.
 */

import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const SKILL_NAME = 'path-simulation'
const SKILL_DESCRIPTION = 'Walk every workflow path before shipping.'

function buildLongSkillMarkdown(): string {
  const steps = Array.from(
    { length: 245 },
    (_, index) => `- Step ${index + 1}: verify path transition ${index + 1} before release.`
  ).join('\n')

  return [
    '---',
    `name: ${SKILL_NAME}`,
    `description: ${SKILL_DESCRIPTION}`,
    'category: workflow',
    '---',
    '',
    '# Path Simulation Checklist',
    '',
    steps,
    ''
  ].join('\n')
}

function seedLockedLongSkill(hermesHome: string): { skillMdPath: string; usagePath: string } {
  const skillsDir = path.join(hermesHome, 'skills')
  const skillDir = path.join(skillsDir, SKILL_NAME)
  fs.mkdirSync(skillDir, { recursive: true })
  const skillMdPath = path.join(skillDir, 'SKILL.md')
  const usagePath = path.join(skillsDir, '.usage.json')
  fs.writeFileSync(skillMdPath, buildLongSkillMarkdown(), 'utf8')
  fs.writeFileSync(
    usagePath,
    JSON.stringify({ [SKILL_NAME]: { locked: true, use_count: 363 } }, null, 2),
    'utf8'
  )

  return { skillMdPath, usagePath }
}

async function openLoadedMarketSkillDialog(page: Page) {
  const search = page.getByRole('textbox', { name: 'Search skills' })
  await expect(search).toBeVisible({ timeout: 30_000 })
  await search.fill(SKILL_NAME)

  const cardButton = page.getByRole('button', { exact: true, name: SKILL_NAME }).first()
  await expect(cardButton).toBeVisible({ timeout: 30_000 })
  await cardButton.click()

  const dialog = page.getByRole('dialog', { name: SKILL_NAME })
  await expect(dialog).toBeVisible({ timeout: 15_000 })
  await expect(dialog.getByText('Path Simulation Checklist')).toBeVisible({ timeout: 15_000 })

  return dialog
}

async function openMarketSkillDialog(page: Page) {
  await page.evaluate(() => {
    window.location.hash = '#/capabilities?tab=skills'
  })

  return openLoadedMarketSkillDialog(page)
}

async function measureEditorViewportGeometry(page: Page) {
  return page.evaluate(() => {
    const dialogContent = document.querySelector<HTMLElement>('[data-slot="dialog-content"]')
    const scroller = dialogContent?.firstElementChild as HTMLElement | null
    const editor = dialogContent?.querySelector<HTMLElement>('[data-slot="skill-editor"]')
    const saveButton = [...(dialogContent?.querySelectorAll('button') ?? [])].find(
      button => button.textContent?.trim() === 'Save'
    )
    const cmContent = editor?.querySelector<HTMLElement>('.cm-content')

    if (!dialogContent || !scroller || !editor || !saveButton || !cmContent) {
      return {
        found: {
          cmContent: Boolean(cmContent),
          dialogContent: Boolean(dialogContent),
          editor: Boolean(editor),
          saveButton: Boolean(saveButton),
          scroller: Boolean(scroller)
        }
      }
    }

    const viewportRect = scroller.getBoundingClientRect()
    const editorRect = editor.getBoundingClientRect()
    const saveRect = saveButton.getBoundingClientRect()
    const cmRect = cmContent.getBoundingClientRect()
    const visibleTop = Math.max(viewportRect.top, cmRect.top)
    const visibleBottom = Math.min(viewportRect.bottom, cmRect.bottom)

    return {
      activeInsideEditor: editor.contains(document.activeElement),
      cmVisibleHeight: Math.max(0, visibleBottom - visibleTop),
      editorTopInViewport: editorRect.top >= viewportRect.top - 1 && editorRect.top < viewportRect.bottom,
      saveFullyVisible:
        saveRect.top >= viewportRect.top - 1 &&
        saveRect.bottom <= viewportRect.bottom + 1 &&
        saveRect.left >= viewportRect.left - 1 &&
        saveRect.right <= viewportRect.right + 1,
      scrollTop: scroller.scrollTop
    }
  })
}

async function verifyMarketDialogLockAndEdit(page: Page, usagePath: string, skillMdPath: string) {
  const dialog = await openMarketSkillDialog(page)

  // Defect 1: real interactive lock toggle in Market dialog, no inert padlock beside Close.
  await expect(dialog.locator('[data-slot="skill-locked-indicator"]')).toHaveCount(0)
  const lockToggle = dialog.locator('[data-slot="skill-lock-toggle"]')
  await expect(lockToggle).toBeVisible()
  await expect(lockToggle).toHaveAttribute('aria-pressed', 'true')
  await expect(lockToggle).toContainText('Locked')

  // Unlock and re-lock persist to skills/.usage.json.
  await lockToggle.click()
  await expect(lockToggle).toHaveAttribute('aria-pressed', 'false')
  await expect(lockToggle).toContainText('Lock')
  await expect.poll(() => JSON.parse(fs.readFileSync(usagePath, 'utf8'))[SKILL_NAME]?.locked).toBe(false)

  await lockToggle.click()
  await expect(lockToggle).toHaveAttribute('aria-pressed', 'true')
  await expect.poll(() => JSON.parse(fs.readFileSync(usagePath, 'utf8'))[SKILL_NAME]?.locked).toBe(true)

  // Defect 2: clicking Edit on a 250-line skill brings the editor + Save button into the viewport immediately.
  const editButton = dialog.getByRole('button', { exact: true, name: 'Edit' })
  await editButton.click()

  const editorSurface = dialog.locator('[data-slot="skill-editor"]')
  await expect(editorSurface.locator('.cm-content')).toBeVisible({ timeout: 15_000 })

  const geom = await measureEditorViewportGeometry(page)
  expect(geom).toMatchObject({ activeInsideEditor: true, editorTopInViewport: true, saveFullyVisible: true })
  expect((geom as { cmVisibleHeight: number }).cmVisibleHeight).toBeGreaterThanOrEqual(120)

  // Re-clicking Edit while already open returns focus to the editor instead of feeling dead.
  await dialog.getByRole('button', { exact: true, name: 'Save' }).focus()
  await editButton.click()
  expect(await measureEditorViewportGeometry(page)).toMatchObject({ activeInsideEditor: true, saveFullyVisible: true })

  // Escape closes only the editor, keeping the skill detail dialog open.
  await page.keyboard.press('Escape')
  await expect(editorSurface).toHaveCount(0)
  await expect(dialog).toBeVisible()
  await expect(dialog.getByText('Path Simulation Checklist')).toBeVisible()

  // Edit again, insert text, Save, and verify persistence on disk + updated preview.
  await editButton.click()
  await expect(editorSurface.locator('.cm-content')).toBeVisible()
  const updatedMarker = 'HADESK_420_SAVED_MARKER'
  await editorSurface.locator('.cm-content').click()
  await page.keyboard.press('Control+End')
  await page.keyboard.type(`\n- ${updatedMarker}\n`)
  await dialog.getByRole('button', { exact: true, name: 'Save' }).click()

  await expect(editorSurface).toHaveCount(0)
  await expect.poll(() => fs.readFileSync(skillMdPath, 'utf8')).toContain(updatedMarker)
  await expect(dialog.getByText(updatedMarker)).toBeVisible({ timeout: 15_000 })

  await page.keyboard.press('Escape')
  await expect(dialog).toHaveCount(0)
}

async function verifyAgentSkillsAndClassicList(page: Page, configPath: string) {
  // Agent → Skills (HADESK-380 Layer 2): save-on-change switch collection + "Find more" hand-off
  // into agent-scoped Hermes Market for detail, lock toggle, and visible inline SKILL.md editor.
  await page.evaluate(() => {
    window.location.hash = '#/settings?agentProfile=default&panel=capabilities&tab=skills'
  })
  const agentSearch = page.getByRole('textbox', { name: /^Search \d+ skills$/ })
  await expect(agentSearch).toBeVisible({ timeout: 30_000 })
  await agentSearch.fill(SKILL_NAME)

  const skillOnSwitch = page.getByRole('switch', { name: `${SKILL_NAME}: On` })
  const skillOffSwitch = page.getByRole('switch', { name: `${SKILL_NAME}: Off` })
  await expect(skillOnSwitch).toBeVisible({ timeout: 15_000 })
  await expect(skillOnSwitch).toBeChecked()
  await skillOnSwitch.click()
  await expect(skillOffSwitch).toBeVisible({ timeout: 15_000 })
  await expect(skillOffSwitch).not.toBeChecked()
  await expect(skillOffSwitch).toBeEnabled({ timeout: 15_000 })
  await expect(page.getByRole('heading', { exact: true, name: 'Off' })).toBeVisible()
  await expect.poll(() => fs.readFileSync(configPath, 'utf8')).toContain(SKILL_NAME)

  await skillOffSwitch.click()
  await expect(skillOnSwitch).toBeVisible({ timeout: 15_000 })
  await expect(skillOnSwitch).toBeChecked()
  await expect(skillOnSwitch).toBeEnabled({ timeout: 15_000 })
  await expect(page.getByRole('heading', { exact: true, name: 'On' })).toBeVisible()
  await expect.poll(() => fs.readFileSync(configPath, 'utf8')).not.toContain(SKILL_NAME)

  await page.getByRole('button', { name: 'Find more' }).click()
  await expect
    .poll(() => {
      const hash = new URL(page.url()).hash
      const [route, query = ''] = hash.replace(/^#/, '').split('?')
      const params = new URLSearchParams(query)

      return { agentProfile: params.get('agentProfile'), route, tab: params.get('tab') }
    })
    .toEqual({ agentProfile: 'default', route: '/capabilities', tab: 'skills' })

  const agentDialog = await openLoadedMarketSkillDialog(page)
  await expect(agentDialog.locator('[data-slot="skill-locked-indicator"]')).toHaveCount(0)
  await expect(agentDialog.locator('[data-slot="skill-lock-toggle"]')).toBeVisible()
  await expect(agentDialog.locator('[data-slot="skill-lock-toggle"]')).toHaveAttribute('aria-pressed', 'true')
  await agentDialog.getByRole('button', { exact: true, name: 'Edit' }).click()
  await expect(agentDialog.locator('[data-slot="skill-editor"] .cm-content')).toBeVisible({ timeout: 15_000 })
  expect(await measureEditorViewportGeometry(page)).toMatchObject({
    activeInsideEditor: true,
    editorTopInViewport: true,
    saveFullyVisible: true
  })
  await page.keyboard.press('Escape')
  await page.keyboard.press('Escape')
  await expect(agentDialog).toHaveCount(0)

  // Classic list view: Edit docks bottom DetailPane inside .master-detail in the visible viewport.
  const classicUrl = new URL(page.url())
  classicUrl.searchParams.set('shell', 'classic')
  classicUrl.hash = '#/capabilities?tab=skills'
  await page.evaluate(() => {
    localStorage.setItem('hermes.desktop.capabilities.catalogCardView', 'false')
  })
  await page.goto(classicUrl.toString())

  await expect(page.locator('html')).not.toHaveAttribute('data-shell', 'portal', { timeout: 60_000 })
  const classicSearch = page.getByRole('textbox', { name: 'Search skills' })
  await expect(classicSearch).toBeVisible({ timeout: 60_000 })
  const listViewBtn = page.getByRole('button', { name: 'List view' })

  if (await listViewBtn.isVisible().catch(() => false)) {
    await listViewBtn.click()
  }

  await classicSearch.fill(SKILL_NAME)

  const editClassic = page.locator('.master-detail main').getByRole('button', { exact: true, name: 'Edit' })
  await expect(editClassic).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.master-detail main [data-slot="skill-locked-indicator"]')).toHaveCount(0)
  await expect(page.locator('.master-detail main').getByRole('switch', { name: SKILL_NAME })).toBeVisible()
  await expect(page.locator('.master-detail main [data-slot="skill-lock-toggle"]')).toBeVisible()
  await editClassic.click()

  const classicSave = page.locator('.master-detail > section').getByRole('button', { exact: true, name: 'Save' })
  await expect(classicSave).toBeVisible({ timeout: 15_000 })
  const classicBox = await classicSave.boundingBox()
  expect(classicBox).not.toBeNull()
  expect(classicBox!.y + classicBox!.height).toBeLessThanOrEqual(860)
}

test('Hermes Market skill detail toggles lock and opens SKILL.md editor visibly across themes, Agent Settings, and Classic', async () => {
  test.setTimeout(180_000)

  await withWebapp('market-skill-lock-edit', async (sandbox, _provider, browser) => {
    const { skillMdPath, usagePath } = seedLockedLongSkill(sandbox.hermesHome)
    seedUiPreferences(
      sandbox.hermesHome,
      { ...DISCOVERY_SPLASHES_SEEN, 'hermes-desktop-mode-v1': 'dark' },
      { overwrite: true }
    )

    const context = await browser.newContext({
      colorScheme: 'dark',
      reducedMotion: 'reduce',
      viewport: { height: 860, width: 1280 }
    })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })
    await context.route('https://nousresearch.github.io/hermes-agent/docs/api/**', route =>
      route.fulfill({ body: '[]', contentType: 'application/json', status: 200 })
    )

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      await verifyMarketDialogLockAndEdit(page, usagePath, skillMdPath)

      // Light mode verification on Market.
      await page.evaluate(() => {
        window.location.hash = '#/settings?tab=config:appearance'
      })
      await expect(page.getByRole('group', { name: 'Color mode', exact: true })).toBeVisible({ timeout: 20_000 })
      await page.locator('label.appearance-thumb', { has: page.locator('input[value="light"]') }).click()
      await expect(page.locator('html')).not.toHaveClass(/\bdark\b/)

      const lightDialog = await openMarketSkillDialog(page)
      await expect(lightDialog.locator('[data-slot="skill-locked-indicator"]')).toHaveCount(0)
      await expect(lightDialog.locator('[data-slot="skill-lock-toggle"]')).toBeVisible()
      await lightDialog.getByRole('button', { exact: true, name: 'Edit' }).click()
      await expect(lightDialog.locator('[data-slot="skill-editor"] .cm-content')).toBeVisible({ timeout: 15_000 })
      expect(await measureEditorViewportGeometry(page)).toMatchObject({
        activeInsideEditor: true,
        editorTopInViewport: true,
        saveFullyVisible: true
      })
      await page.keyboard.press('Escape')
      await page.keyboard.press('Escape')
      await expect(lightDialog).toHaveCount(0)

      await verifyAgentSkillsAndClassicList(page, path.join(sandbox.hermesHome, 'config.yaml'))
    } finally {
      await context.close()
    }
  })
})
