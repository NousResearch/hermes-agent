/**
 * Real-build Webapp E2E for HADESK-610: browser-hosted HTML file previews preserve
 * inline <style> sheets even when CSS comments, strings, SVG data URIs, CDO tokens,
 * or compact range queries contain tag-like `<...` sequences, while letting embedded code run
 * without granting same-origin access or external requests.
 */

import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Frame, type Page, test } from '@playwright/test'

import { coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

const SESSION_ID = 'e2e-preview-html-styles-sess'
const SESSION_TITLE = 'HTML preview inline styles E2E'

const STYLED_REPORT_HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Release Status Report</title>
<style>
/* Layout guide: place this stylesheet in <head> and start <body> with:
     <link rel="stylesheet" href="/theme.css">
     <div class="sky" aria-hidden="true"></div>
*/
<!-- body { margin: 0; background-color: rgb(28, 22, 42); color: rgb(243, 238, 252); font-family: sans-serif; } -->
h1 { color: rgb(255, 126, 219); }
.empty-filter { display: none; }
div/*<body>*/.compound-row { border-left: 6px solid rgb(54, 249, 246); padding-left: 12px; }
.tag-chip::before { content: "<ready>"; }
.svg-swatch {
  width: 24px;
  height: 24px;
  background-image: url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' width='8' height='8'><rect width='8' height='8' fill='lime'/></svg>");
}
@media (width<2000px) {
  .range-card { border-top: 5px solid rgb(114, 241, 184); padding: 12px; }
}
</style>
<script>window.document.body?.setAttribute('data-script-ran', '1')</script>
</head>
<body>
  <main class="range-card">
    <h1>Release Status Report</h1>
    <p class="empty-filter">No items match the current filter.</p>
    <div class="compound-row">
      <span class="tag-chip"> Build green</span>
      <div class="svg-swatch"></div>
      <button onclick="this.textContent = 'Mobile selected'">Mobile</button>
      <a id="ref-link" href="https://example.test/notes">External reference</a>
    </div>
  </main>
  <script>window.document.body.dataset.scriptRan = '1'</script>
</body>
</html>
`

function seedStyledHtmlSession(hermesHome: string, env: Record<string, string>, cwd: string, htmlPath: string): void {
  const python = process.env.HERMES_E2E_PYTHON || 'python3'
  const script = `
import sys
from pathlib import Path
from gateway.owner_identity import host_owner_subject
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

home, sid, title, cwd, html_path = sys.argv[1:6]

with open_persistence(profile_scope(home=Path(home))) as db:
    db.sessions.create(
        NewSession(
            session_id=sid,
            source="desktop",
            model="mock-model",
            cwd=cwd,
            user_id=host_owner_subject(),
            profile_name="default",
        )
    )
    db.sessions.set_title(sid, title)
    db.messages.append_batch(sid, [NewMessage.from_live(m) for m in [
        {"role": "user", "content": "Share status-report.html."},
        {"role": "assistant", "content": f"Report ready:\\n\\n- [status-report.html]({html_path})"},
    ]])
`

  execFileSync(python, ['-c', script, hermesHome, SESSION_ID, SESSION_TITLE, cwd, htmlPath], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env,
    timeout: 60_000
  })
}

async function findPreviewContentFrame(page: Page): Promise<Frame | null> {
  for (const frame of page.frames()) {
    if (frame === page.mainFrame()) {
      continue
    }

    const heading = await frame
      .evaluate(() => window.document.querySelector('h1')?.textContent?.trim() || '')
      .catch(() => '')

    if (heading === 'Release Status Report') {
      return frame
    }
  }

  return null
}

test('HADESK-610: Webapp HTML file preview preserves inline styles with tag-like CSS tokens and isolates interactive controls', async () => {
  test.setTimeout(180_000)

  await withWebapp('preview-html-styles', async (sandbox, _provider, browser) => {
    const workspace = path.join(sandbox.root, 'workspace')
    fs.mkdirSync(workspace, { recursive: true })

    const htmlPath = path.join(workspace, 'status-report.html')
    fs.writeFileSync(htmlPath, STYLED_REPORT_HTML, 'utf8')

    seedStyledHtmlSession(sandbox.hermesHome, coreAppEnv(sandbox), workspace, htmlPath)

    const context = await browser.newContext({
      reducedMotion: 'reduce',
      viewport: { width: 1360, height: 860 }
    })

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await page.getByText(SESSION_TITLE, { exact: true }).first().click({ timeout: 30_000 })

      const openButton = page
        .getByRole('listitem')
        .filter({ hasText: 'status-report.html' })
        .getByRole('button', { name: 'Open preview' })
      await expect(openButton).toBeVisible({ timeout: 15_000 })
      await openButton.click()

      let contentFrame: Frame | null = null
      await expect
        .poll(
          async () => {
            contentFrame = await findPreviewContentFrame(page)

            return contentFrame !== null
          },
          { timeout: 20_000 }
        )
        .toBe(true)

      const rendered = await contentFrame!.evaluate(() => {
        const doc = window.document
        const h1 = doc.querySelector('h1')
        const emptyFilter = doc.querySelector('.empty-filter')
        const compoundRow = doc.querySelector('.compound-row')
        const tagChip = doc.querySelector('.tag-chip')
        const svgSwatch = doc.querySelector('.svg-swatch')
        const rangeCard = doc.querySelector('.range-card')

        return {
          bodyBg: window.getComputedStyle(doc.body).backgroundColor,
          compoundBorderLeft: compoundRow ? window.getComputedStyle(compoundRow).borderLeftWidth : '',
          emptyFilterDisplay: emptyFilter ? window.getComputedStyle(emptyFilter).display : '',
          h1Color: h1 ? window.getComputedStyle(h1).color : '',
          rangeCardBorderTop: rangeCard ? window.getComputedStyle(rangeCard).borderTopWidth : '',
          scriptRan: doc.body.dataset.scriptRan ?? null,
          svgSwatchBg: svgSwatch ? window.getComputedStyle(svgSwatch).backgroundImage : '',
          tagChipBefore: tagChip ? window.getComputedStyle(tagChip, '::before').content : ''
        }
      })

      expect(rendered.bodyBg).toBe('rgb(28, 22, 42)')
      expect(rendered.h1Color).toBe('rgb(255, 126, 219)')
      expect(rendered.emptyFilterDisplay).toBe('none')
      expect(rendered.compoundBorderLeft).toBe('6px')
      expect(rendered.tagChipBefore).toBe('"<ready>"')
      expect(rendered.svgSwatchBg).toContain('data:image/svg+xml')
      expect(rendered.rangeCardBorderTop).toBe('5px')
      expect(rendered.scriptRan).toBe('1')

      // Also mount the same shell directly as on Desktop, without the
      // additional policy supplied by the Webapp's preview endpoint.
      const shell = await contentFrame!.parentFrame()!.frameElement()
      const srcdoc = await shell.getAttribute('srcdoc')
      expect(srcdoc).toBeTruthy()
      const direct = await context.newPage()
      await direct.goto('data:text/html,<body></body>')
      await direct.evaluate(html => {
        const frame = document.createElement('iframe')
        frame.sandbox.add('allow-scripts')
        frame.srcdoc = html
        document.body.append(frame)
      }, srcdoc!)
      await expect.poll(async () => Boolean(await findPreviewContentFrame(direct))).toBe(true)
      const attempted: string[] = []
      await context.route('https://example.test/**', route => {
        attempted.push(route.request().url())
        return route.abort()
      })
      for (const frame of [contentFrame!, (await findPreviewContentFrame(direct))!]) {
        const button = frame.getByRole('button')
        await button.click()
        await expect(button).toHaveText('Mobile selected')
        expect(await frame.evaluate(() => window.origin)).toBe('null')
        expect(await frame.evaluate(() => fetch('https://example.test/data').then(() => 'sent', () => 'blocked'))).toBe('blocked')
        const navigated = frame.page().waitForEvent('framenavigated', {predicate: candidate => candidate === frame, timeout: 6000})
        await frame.locator('#ref-link').click()
        await navigated
        expect(attempted).toEqual([])
      }
    } finally {
      await context.close()
    }
  })
})