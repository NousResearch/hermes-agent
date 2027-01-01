/**
 * Real-build Webapp E2E for HADESK-152: browser-hosted file previews watch the
 * underlying file via `/api/fs/stat` and auto-refresh on disk edits (HTML iframe
 * previews and Markdown/text previews), then stop polling when the preview closes.
 */

import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

const SESSION_ID = 'e2e-preview-refresh-sess'
const SESSION_TITLE = 'Browser preview refresh E2E'

function seedPreviewSession(
  hermesHome: string,
  env: Record<string, string>,
  cwd: string,
  htmlPath: string,
  mdPath: string
): void {
  const python = process.env.HERMES_E2E_PYTHON || 'python3'
  const script = `
import sys
from pathlib import Path
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

home, sid, title, cwd, html_path, md_path = sys.argv[1:7]

with open_persistence(profile_scope(home=Path(home))) as db:
    db.sessions.create(NewSession(session_id=sid, source="desktop", model="mock-model", cwd=cwd))
    db.sessions.set_title(sid, title)
    db.messages.append_batch(sid, [NewMessage.from_live(m) for m in [
        {"role": "user", "content": "Share links to report.html and notes.md."},
        {"role": "assistant", "content": f"Preview files ready:\\n\\n- [report.html]({html_path})\\n- [notes.md]({md_path})"},
    ]])
`

  execFileSync(python, ['-c', script, hermesHome, SESSION_ID, SESSION_TITLE, cwd, htmlPath, mdPath], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env,
    timeout: 60_000
  })
}

async function readPreviewDocumentText(page: Page): Promise<string> {
  for (const frame of page.frames()) {
    if (frame === page.mainFrame()) {
      continue
    }

    const text = await frame
      .evaluate(() => document.body?.innerText?.trim() || '')
      .catch(() => '')

    if (text) {
      return text
    }
  }

  return ''
}

test('HADESK-152: browser-hosted HTML and Markdown file previews auto-refresh on disk edits and stop polling on close', async () => {
  test.setTimeout(180_000)

  await withWebapp('preview-file-refresh', async (sandbox, _provider, browser) => {
    const workspace = path.join(sandbox.root, 'workspace')
    fs.mkdirSync(workspace, { recursive: true })

    const htmlPath = path.join(workspace, 'report.html')
    const mdPath = path.join(workspace, 'notes.md')

    fs.writeFileSync(
      htmlPath,
      '<!doctype html><html><body><main><h1>Preview HTML v1</h1><p>Initial build output</p></main></body></html>',
      'utf8'
    )
    fs.writeFileSync(mdPath, '# Preview Note v1\n\nOriginal markdown content.\n', 'utf8')

    seedPreviewSession(sandbox.hermesHome, coreAppEnv(sandbox), workspace, htmlPath, mdPath)

    const context = await browser.newContext({
      reducedMotion: 'reduce',
      viewport: { width: 1360, height: 860 }
    })

    try {
      const page = await context.newPage()
      const statRequests: string[] = []

      page.on('request', request => {
        if (request.url().includes('/api/fs/stat')) {
          statRequests.push(request.url())
        }
      })

      await page.goto(webappLaunchLink(sandbox))
      await page.getByText(SESSION_TITLE, { exact: true }).first().click({ timeout: 30_000 })

      // 1. Open report.html preview from the chat attachment and confirm initial HTML renders in the sandboxed iframe.
      const htmlOpenButton = page
        .getByRole('listitem')
        .filter({ hasText: 'report.html' })
        .getByRole('button', { name: 'Open preview' })
      await expect(htmlOpenButton).toBeVisible({ timeout: 15_000 })
      await htmlOpenButton.click()

      await expect
        .poll(() => readPreviewDocumentText(page), { timeout: 20_000 })
        .toContain('Preview HTML v1')

      // Confirm /api/fs/stat watch is active.
      await expect
        .poll(() => statRequests.some(url => decodeURIComponent(url).includes('report.html')), { timeout: 15_000 })
        .toBe(true)

      // 2. Rewrite report.html on disk via atomic replace without touching the UI.
      const tmpHtml = path.join(workspace, '.report.html.tmp')
      fs.writeFileSync(
        tmpHtml,
        '<!doctype html><html><body><main><h1>Preview HTML v2</h1><p>Auto-refreshed live from disk</p></main></body></html>',
        'utf8'
      )
      fs.renameSync(tmpHtml, htmlPath)

      await expect
        .poll(() => readPreviewDocumentText(page), { timeout: 15_000 })
        .toContain('Preview HTML v2')
      expect(await readPreviewDocumentText(page)).not.toContain('Preview HTML v1')

      // 3. Open notes.md preview and confirm Markdown previews also auto-refresh on disk edits.
      const mdOpenButton = page
        .getByRole('listitem')
        .filter({ hasText: 'notes.md' })
        .getByRole('button', { name: 'Open preview' })
      await expect(mdOpenButton).toBeVisible({ timeout: 15_000 })
      await mdOpenButton.click()

      await expect(page.getByText('Preview Note v1', { exact: true })).toBeVisible({ timeout: 15_000 })

      fs.writeFileSync(mdPath, '# Preview Note v2\n\nUpdated markdown content.\n', 'utf8')

      await expect(page.getByText('Preview Note v2', { exact: true })).toBeVisible({ timeout: 15_000 })
      await expect(page.getByText('Preview Note v1', { exact: true })).toHaveCount(0)

      // 4. Close every open preview tab and verify /api/fs/stat polling stops completely.
      const previewTabCloses = page
        .getByRole('tab', { name: /report\.html|notes\.md/ })
        .getByRole('button', { name: 'Close' })
      while ((await previewTabCloses.count()) > 0) {
        const before = await previewTabCloses.count()
        await previewTabCloses.first().click()
        await expect.poll(() => previewTabCloses.count(), { timeout: 5_000 }).toBeLessThan(before)
      }

      // Allow any in-flight stat tick to settle, then confirm zero further polling over >2 poll intervals.
      await page.waitForTimeout(500)
      const statCountAfterClose = statRequests.length
      await page.waitForTimeout(3_500)
      expect(statRequests.length).toBe(statCountAfterClose)
    } finally {
      await context.close()
    }
  })
})
