/**
 * Server-backed File Browser rename in the built Webapp, end to end with a real
 * gateway (`hermes serve`) and real Chromium (HADESK-147).
 *
 * Covers:
 *  - context-menu Rename (with Remote Trash / Delete still absent);
 *  - open Preview/Editor tab retargeting after rename + saving edits to the new path;
 *  - F2 keyboard rename of a folder preserving nested files;
 *  - conflict refusal (409) leaving both files intact and surfacing an error toast;
 *  - server-side security rejection of traversal and sensitive files (.env);
 *  - older-gateway compatibility: when `/api/status` omits `fs_rename`, the F2/Enter
 *    guard and context-menu hide stay active.
 */
import { spawnSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { composer, webappLaunchLink, withWebapp } from './harness'

async function openFileBrowser(page: Page) {
  const tree = page.locator('[data-project-tree]')

  if (await tree.isVisible().catch(() => false)) {
    return tree
  }

  const filesTab = page.getByRole('tab', { name: 'Files' }).first()
  if (await filesTab.isVisible().catch(() => false)) {
    await filesTab.click()
    await expect(tree).toBeVisible({ timeout: 30_000 })

    return tree
  }

  const showRight = page.getByRole('button', { name: 'Show right sidebar' }).first()
  if (await showRight.isVisible().catch(() => false)) {
    await showRight.click()
  }

  const addTool = page.getByRole('button', { name: 'Open in this panel' }).first()
  await expect(addTool).toBeVisible({ timeout: 60_000 })
  await addTool.click()
  await page.getByRole('menuitem', { name: 'Files' }).first().click()
  await expect(tree).toBeVisible({ timeout: 60_000 })

  return tree
}

test('HADESK-147: browser File Browser renames files/folders via /api/fs/rename, retargets preview, and preserves older-gateway guard', async () => {
  await withWebapp('file-browser-rename', async (sandbox, _provider, browser) => {
    const workspace = path.join(sandbox.root, 'project')
    fs.mkdirSync(path.join(workspace, 'docs'), { recursive: true })
    fs.writeFileSync(path.join(workspace, 'notes.txt'), 'initial body\n')
    fs.writeFileSync(path.join(workspace, 'existing.txt'), 'keep existing\n')
    fs.writeFileSync(path.join(workspace, 'docs', 'guide.md'), '# guide\n')
    fs.writeFileSync(path.join(workspace, '.env'), 'SECRET_KEY=do-not-touch\n')

    const gitEnv = {
      ...process.env,
      GIT_AUTHOR_EMAIL: 'test@example.com',
      GIT_AUTHOR_NAME: 'Test',
      GIT_COMMITTER_EMAIL: 'test@example.com',
      GIT_COMMITTER_NAME: 'Test'
    }
    expect(spawnSync('git', ['init'], { cwd: workspace, env: gitEnv }).status).toBe(0)
    expect(spawnSync('git', ['add', 'notes.txt', 'existing.txt', 'docs/guide.md'], { cwd: workspace, env: gitEnv }).status).toBe(0)
    expect(spawnSync('git', ['commit', '-m', 'init'], { cwd: workspace, env: gitEnv }).status).toBe(0)

    fs.appendFileSync(
      path.join(sandbox.hermesHome, 'config.yaml'),
      `\nterminal:\n  backend: local\n  cwd: ${JSON.stringify(workspace)}\n`
    )

    const launchUrl = webappLaunchLink(sandbox)
    const origin = new URL(launchUrl).origin

    // 1. Supported gateway: context-menu rename, open preview tab retarget + save, F2 folder rename, conflict guard.
    const context = await browser.newContext({ viewport: { width: 1400, height: 880 } })
    try {
      const page = await context.newPage()
      await page.goto(launchUrl)
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      const tree = await openFileBrowser(page)
      const notesRow = tree.locator('[data-slot="tree-row"]').filter({ hasText: 'notes.txt' }).first()
      await expect(notesRow).toBeVisible({ timeout: 60_000 })

      // Double-click notes.txt to open it in the Preview pane and confirm reading works.
      await notesRow.dblclick()
      await expect(page.getByRole('tab', { name: /notes\.txt/ }).first()).toBeVisible({ timeout: 30_000 })
      await expect(page.getByText('initial body').first()).toBeVisible({ timeout: 30_000 })

      // Switch back to Files tab to rename notes.txt while its Preview tab stays open.
      await page.getByRole('tab', { name: 'Files' }).first().click()
      await expect(notesRow).toBeVisible({ timeout: 15_000 })

      // Right-click notes.txt: Rename is shown; Delete (Remote Trash) stays hidden.
      await notesRow.click({ button: 'right' })
      const renameItem = page.getByRole('menuitem', { name: 'Rename…' })
      await expect(renameItem).toBeVisible({ timeout: 15_000 })
      await expect(page.getByRole('menuitem', { name: 'Delete' })).toHaveCount(0)

      // Commit inline rename notes.txt -> renamed-notes.txt.
      await renameItem.click()
      const input = page.getByLabel('New name')
      await expect(input).toBeVisible({ timeout: 10_000 })
      await input.fill('renamed-notes.txt')
      await input.press('Enter')

      // Disk and tree both reflect the rename.
      await expect.poll(() => fs.existsSync(path.join(workspace, 'renamed-notes.txt'))).toBe(true)
      expect(fs.existsSync(path.join(workspace, 'notes.txt'))).toBe(false)
      expect(fs.readFileSync(path.join(workspace, 'renamed-notes.txt'), 'utf8')).toBe('initial body\n')

      const renamedRow = tree.locator('[data-slot="tree-row"]').filter({ hasText: 'renamed-notes.txt' }).first()
      await expect(renamedRow).toBeVisible({ timeout: 30_000 })
      await expect(tree.locator('[data-slot="tree-row"]').filter({ hasText: /^notes\.txt$/ })).toHaveCount(0)

      // Open preview tab retargeted in-place to renamed-notes.txt; editing & saving writes to the new file.
      const renamedTab = page.getByRole('tab', { name: /renamed-notes\.txt/ }).first()
      await expect(renamedTab).toBeVisible({ timeout: 15_000 })
      await expect(page.getByRole('tab', { name: /^notes\.txt$/ })).toHaveCount(0)
      await renamedTab.click()
      await expect(page.getByText('initial body').first()).toBeVisible({ timeout: 15_000 })
      const editBtn = page.getByRole('button', { name: /^Edit$/i }).first()
      await expect(editBtn).toBeVisible({ timeout: 15_000 })
      await editBtn.click()
      const editor = page.locator('textarea, [contenteditable="true"]').filter({ visible: true }).last()
      await expect(editor).toBeVisible({ timeout: 15_000 })
      await editor.fill('saved after rename\n')
      await page.getByRole('button', { name: /^Save$/i }).first().click()
      await expect
        .poll(() => fs.readFileSync(path.join(workspace, 'renamed-notes.txt'), 'utf8'))
        .toContain('saved after rename')
      expect(fs.existsSync(path.join(workspace, 'notes.txt'))).toBe(false)

      // Switch back to Files tab for F2 folder rename and conflict guard.
      await page.getByRole('tab', { name: 'Files' }).first().click()
      await expect(renamedRow).toBeVisible({ timeout: 15_000 })

      // F2 keyboard shortcut renames a directory in place while preserving nested files.
      const docsRow = tree.locator('[data-slot="tree-row"]').filter({ hasText: 'docs' }).first()
      await expect(docsRow).toBeVisible({ timeout: 15_000 })
      await docsRow.click()
      await page.keyboard.press('F2')
      const dirInput = page.getByLabel('New name')
      await expect(dirInput).toBeVisible({ timeout: 10_000 })
      await dirInput.fill('handbook')
      await dirInput.press('Enter')

      await expect.poll(() => fs.existsSync(path.join(workspace, 'handbook', 'guide.md'))).toBe(true)
      expect(fs.existsSync(path.join(workspace, 'docs'))).toBe(false)
      await expect(tree.locator('[data-slot="tree-row"]').filter({ hasText: 'handbook' }).first()).toBeVisible({
        timeout: 30_000
      })

      // Conflict refusal: renaming renamed-notes.txt onto existing.txt leaves both files intact.
      await renamedRow.click({ button: 'right' })
      await page.getByRole('menuitem', { name: 'Rename…' }).click()
      const conflictInput = page.getByLabel('New name')
      await expect(conflictInput).toBeVisible({ timeout: 10_000 })
      await conflictInput.fill('existing.txt')
      await conflictInput.press('Enter')

      await expect(page.getByText(/Path already exists/i).first()).toBeVisible({ timeout: 15_000 })
      expect(fs.readFileSync(path.join(workspace, 'existing.txt'), 'utf8')).toBe('keep existing\n')
      expect(fs.readFileSync(path.join(workspace, 'renamed-notes.txt'), 'utf8')).toContain('saved after rename')

      // Server-side security check via browser bridge: traversal and .env rename are refused.
      const securityResults = await page.evaluate(
        async ({ envPath, filePath }) => {
          const run = async (p: string, name: string) => {
            try {
              await (window as any).hermesDesktop.renamePath(p, name)
              return 'ok'
            } catch (error) {
              return error instanceof Error ? error.message : String(error)
            }
          }

          return {
            envRename: await run(envPath, 'public.txt'),
            traversal: await run(filePath, '../escape.txt')
          }
        },
        { envPath: path.join(workspace, '.env'), filePath: path.join(workspace, 'renamed-notes.txt') }
      )
      expect(securityResults.envRename).toMatch(/403|not allowed/i)
      expect(securityResults.traversal).toMatch(/400|Invalid name/i)
      expect(fs.readFileSync(path.join(workspace, '.env'), 'utf8')).toBe('SECRET_KEY=do-not-touch\n')
    } finally {
      await context.close()
    }

    // 2. Older-gateway simulation: strip `fs_rename` from `/api/status` and confirm F2 + context-menu stay guarded.
    const legacyContext = await browser.newContext({ viewport: { width: 1400, height: 880 } })
    try {
      const legacyPage = await legacyContext.newPage()
      await legacyPage.route('**/api/status*', async route => {
        const response = await route.fetch()
        const body = await response.json()
        delete body.fs_rename
        await route.fulfill({ body: JSON.stringify(body), contentType: 'application/json', response })
      })

      await legacyPage.goto(webappLaunchLink(sandbox))
      await expect(composer(legacyPage)).toBeVisible({ timeout: 120_000 })

      const legacyTree = await openFileBrowser(legacyPage)
      const existingRow = legacyTree.locator('[data-slot="tree-row"]').filter({ hasText: 'existing.txt' }).first()
      await expect(existingRow).toBeVisible({ timeout: 60_000 })

      // Context menu hides both Rename and Delete on an older gateway.
      await existingRow.click({ button: 'right' })
      await expect(legacyPage.getByRole('menuitem', { name: 'Copy path' })).toBeVisible({ timeout: 15_000 })
      await expect(legacyPage.getByRole('menuitem', { name: 'Rename…' })).toHaveCount(0)
      await expect(legacyPage.getByRole('menuitem', { name: 'Delete' })).toHaveCount(0)
      await legacyPage.keyboard.press('Escape')

      // F2 and Enter remain guarded against an older gateway.
      await existingRow.click()
      await legacyPage.keyboard.press('F2')
      await legacyPage.keyboard.press('Enter')
      await expect(legacyPage.getByLabel('New name')).toHaveCount(0)
      expect(origin).toContain('127.0.0.1')
    } finally {
      await legacyContext.close()
    }
  })
})
