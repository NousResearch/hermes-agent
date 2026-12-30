import { execFileSync } from 'node:child_process'
import { appendFileSync, cpSync, mkdirSync } from 'node:fs'
import path from 'node:path'

import { expect, test } from '@playwright/test'

import { coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

const SESSION = 'rendering-regression'
const BOARD = '1234abcd'
const PLUGIN = process.env.HERMES_E2E_GENUI_SOURCE

// Optional integration with a GenUI source checkout. The browser receives no
// plugin code, just the real gateway's profile-scoped Markdown REST response.
test('loads a saved response with linked citations and a server-only board', async ({}, testInfo) => {
  test.skip(!PLUGIN, 'set HERMES_E2E_GENUI_SOURCE to the compatible GenUI checkout')

  await withWebapp('response-rendering', async (sandbox, _provider, browser) => {
    const plugins = path.join(sandbox.hermesHome, 'plugins')
    mkdirSync(plugins, { recursive: true })
    cpSync(PLUGIN!, path.join(plugins, 'hermes-genui'), {
      recursive: true,
      filter: source => !['.git', 'desktop', 'web', 'tests', '__pycache__'].includes(path.basename(source))
    })
    appendFileSync(path.join(sandbox.hermesHome, 'config.yaml'), '\nplugins:\n  enabled: [hermes-genui]\n')
    const script = `
import json, sys
from pathlib import Path
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
home, session, board = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
folder = home / "plugin-data" / "hermes-genui" / "blocks"
folder.mkdir(parents=True, exist_ok=True)
(folder / f"{board}.json").write_text(json.dumps([{"type": "heading", "text": "Board from stored payload"}]))
text = "A retained claim.\ue200citeturn8view0\ue201 ([Reviewed source](<https://example.com/review>))"
text += " [Original link](https://example.org/citeturn1view2?q=citeturn1view3) citeturn1view4."
text += f'\\n\\n::blocks{{id="{board}"}}'
with open_persistence(profile_scope(home=home)) as db:
    db.sessions.create(NewSession(session_id=session, source="desktop", model="mock-model"))
    db.sessions.set_title(session, "Response rendering regression")
    db.messages.append_batch(session, [NewMessage.from_live(m) for m in [
        {"role": "user", "content": "Show a report."}, {"role": "assistant", "content": text},
    ]])
`
    execFileSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', script, sandbox.hermesHome, SESSION, BOARD], {
      cwd: REPO_ROOT,
      env: coreAppEnv(sandbox),
      timeout: 60_000
    })

    const page = await browser.newPage({ viewport: { width: 1280, height: 860 } })
    await page.goto(webappLaunchLink(sandbox))
    await page
      .getByRole('button', { name: /Response rendering regression/ })
      .first()
      .click()
    await expect(page.getByRole('link', { name: 'Reviewed source' })).toHaveAttribute(
      'href',
      'https://example.com/review'
    )
    await expect(page.getByRole('link', { name: 'Original link' })).toHaveAttribute(
      'href',
      'https://example.org/citeturn1view2?q=citeturn1view3'
    )
    await expect(page.getByText('Board from stored payload', { exact: false })).toBeVisible()
    const reply = page.getByText('A retained claim.', { exact: false })
    await expect(reply).not.toContainText('turn8view0')
    await expect(page.getByText(`::blocks{id="${BOARD}"}`, { exact: true })).toHaveCount(0)
    await testInfo.attach('verified transcript', { body: await page.screenshot(), contentType: 'image/png' })
  })
})
