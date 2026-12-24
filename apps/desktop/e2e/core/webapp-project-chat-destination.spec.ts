import path from 'node:path'
import { DatabaseSync } from 'node:sqlite'

import { expect, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, storedSessionForMarker, webappLaunchLink, withWebapp } from './harness'

test('A project draft shows its destination and files the chat on first send', async () => {
  await withWebapp('project-chat-destination', async (sandbox, provider, browser) => {
    const projectName = 'Orbit Launch'
    const marker = 'U319-projectchat'
    const reply = 'Project chat reply.'
    provider.script(marker, [{ text: [reply] }])
    seedUiPreferences(
      sandbox.hermesHome,
      {
        ...DISCOVERY_SPLASHES_SEEN,
        'hermes.desktop.guidance.v1': JSON.stringify({
          firstTimeSplash: 'seen',
          renameSplash: 'not_applicable',
          usageStatsOffer: 'cleared'
        })
      },
      { overwrite: true }
    )

    const context = await browser.newContext({ reducedMotion: 'reduce', viewport: { width: 1280, height: 860 } })
    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      const agent = page.locator('[data-slot="agent-heading"]').first()
      await agent.hover()
      await agent.getByRole('button', { name: /^Agent actions:/ }).click()
      await page.getByRole('menuitem', { name: 'New project', exact: true }).click()
      const dialog = page.locator('[data-slot="portal-create-project-dialog"]')
      await dialog.getByRole('textbox').fill(projectName)
      await dialog.getByRole('button', { name: 'Create project', exact: true }).click()

      const project = page.locator('[data-slot="portal-project-group"]').filter({ hasText: projectName })
      await project.locator('[data-slot="portal-project-item"]').click({ button: 'right' })
      await page.getByRole('menuitem', { name: 'New chat', exact: true }).click()

      const destination = page.locator('[data-slot="composer-project-destination"]')
      await expect(project.locator('[data-slot="portal-project-draft-chat"]')).toBeVisible()
      await expect.soft(destination).toContainText(projectName, { timeout: 5_000 })

      const editor = composer(page)
      await editor.fill(`${marker} Reply with a short confirmation.`)
      await editor.press('Enter')
      await expect(page.getByText(reply, { exact: true }).first()).toBeVisible({ timeout: 60_000 })

      const projects = new DatabaseSync(path.join(sandbox.hermesHome, 'projects.db'), { readOnly: true })
      const state = new DatabaseSync(path.join(sandbox.hermesHome, 'state.db'), { readOnly: true })
      try {
        const created = projects.prepare('SELECT id FROM projects WHERE name = ?').get(projectName)
        expect(created?.id).toEqual(expect.any(String))
        const storedId = storedSessionForMarker(sandbox, 'default', marker)
        expect(storedId).toEqual(expect.any(String))
        const session = state.prepare('SELECT project_id FROM sessions WHERE id = ?').get(storedId)
        expect(session?.project_id).toBe(created?.id)
      } finally {
        state.close()
        projects.close()
      }
      await expect(project.locator('[data-slot="portal-project-draft-chat"]')).toHaveCount(0)
      await expect(project.locator('.portal-session-row')).toHaveCount(1)
      await expect(destination).toContainText(projectName)
    } finally {
      await context.close()
    }
  })
})
