import { execFileSync } from 'node:child_process'

import { expect, test } from '@playwright/test'

import { coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

const SESSION_ID = 'e2e-tool-preview-sess'
const SESSION_TITLE = 'Tool preview E2E session'
const TERMINAL_TAIL = 'E2E_TERMINAL_TAIL_MARKER_9911'
const PATCH_DIFF_TAIL = 'E2E_WHOLE_PATCH_DIFF_MARKER_7722'

function seedToolHeavySession(hermesHome: string, env: Record<string, string>): {
  fullMessagesBytes: number
  terminalRowId: number
} {
  const python = process.env.HERMES_E2E_PYTHON || 'python3'

  const script = `
import json, sys
from pathlib import Path
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

home = Path(sys.argv[1])
sid = sys.argv[2]
title = sys.argv[3]
term_tail = sys.argv[4]
patch_tail = sys.argv[5]

term_body = json.dumps({
    "output": ("pytest pass line ok\\n" * 1600) + term_tail,
    "exit_code": 0,
})
read_body = json.dumps({
    "content": ("1|def inspect_target(): return True\\n" * 900) + "E2E_READ_TAIL_MARKER",
    "total_lines": 900,
    "file_size": 31000,
})
patch_diff = "@@ -1,2 +1,300 @@\\n" + ("+added_diff_line = True\\n" * 220) + f"+{patch_tail}\\n"
patch_body = json.dumps({"path": "src/demo.py", "inline_diff": patch_diff, "success": True})

with open_persistence(profile_scope(home=home)) as db:
    db.sessions.create(NewSession(session_id=sid, source="desktop", model="mock-model"))
    db.sessions.set_title(sid, title)
    db.messages.append_batch(sid, [NewMessage.from_live(m) for m in [
        {"role": "user", "content": "Run tests, inspect src/demo.py, and apply the patch."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call-term-1", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": "pytest -q"})}},
            {"id": "call-read-1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/demo.py"})}},
            {"id": "call-patch-1", "type": "function", "function": {"name": "patch", "arguments": json.dumps({"path": "src/demo.py"})}},
        ]},
        {"role": "tool", "content": term_body, "tool_call_id": "call-term-1", "tool_name": "terminal"},
        {"role": "tool", "content": read_body, "tool_call_id": "call-read-1", "tool_name": "read_file"},
        {"role": "tool", "content": patch_body, "tool_call_id": "call-patch-1", "tool_name": "patch"},
        {"role": "assistant", "content": "All checks passed and src/demo.py is patched."},
    ]])
    rows = [r.as_wire_row() for r in db.messages.read_transcript(sid)]
    term_row = next(r for r in rows if r.get("tool_call_id") == "call-term-1")
    full_bytes = len(json.dumps({"session_id": sid, "messages": rows}).encode("utf-8"))
    print(json.dumps({"terminalRowId": int(term_row["id"]), "fullMessagesBytes": full_bytes}))
`

  const raw = execFileSync(python, ['-c', script, hermesHome, SESSION_ID, SESSION_TITLE, TERMINAL_TAIL, PATCH_DIFF_TAIL], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env,
    timeout: 60_000
  })

  return JSON.parse(raw.trim()) as { fullMessagesBytes: number; terminalRowId: number }
}

test('Webapp loads 2 KB previews on initial transcript open, keeps patch diffs whole, and expands on Show all', async () => {
  await withWebapp('tool-output-previews', async (sandbox, _provider, browser) => {
    const seeded = seedToolHeavySession(sandbox.hermesHome, coreAppEnv(sandbox))
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })

    try {
      const page = await context.newPage()

      const previewResponses: Array<{ bytes: number; body: any; url: string }> = []
      const expandedResponses: Array<{ bytes: number; body: any; url: string }> = []

      page.on('response', async response => {
        const url = response.url()

        if (response.status() !== 200) {
          return
        }

        if (url.includes(`/api/sessions/${SESSION_ID}/messages?`) && url.includes('tool_preview_chars=2048')) {
          const text = await response.text().catch(() => '')

          if (text) {
            previewResponses.push({ bytes: Buffer.byteLength(text, 'utf8'), body: JSON.parse(text), url })
          }
        } else if (url.includes(`/api/sessions/${SESSION_ID}/messages/${seeded.terminalRowId}`)) {
          const text = await response.text().catch(() => '')

          if (text) {
            expandedResponses.push({ bytes: Buffer.byteLength(text, 'utf8'), body: JSON.parse(text), url })
          }
        }
      })

      await page.goto(webappLaunchLink(sandbox))

      const sessionButton = page.getByRole('button', { name: new RegExp(SESSION_TITLE) }).first()
      await expect(sessionButton).toBeVisible({ timeout: 120_000 })
      await sessionButton.click()

      await expect(page.getByText('All checks passed and src/demo.py is patched.')).toBeVisible({ timeout: 30_000 })

      // Verify the initial page came through with opt-in 2 KB previews and substantially fewer bytes.
      await expect.poll(() => previewResponses.length, { timeout: 15_000 }).toBeGreaterThan(0)
      const initial = previewResponses[0]!
      expect(initial.bytes).toBeLessThan(seeded.fullMessagesBytes * 0.4)

      const wireMessages: any[] = initial.body.messages ?? []
      const termMsg = wireMessages.find(m => m.tool_call_id === 'call-term-1')
      const readMsg = wireMessages.find(m => m.tool_call_id === 'call-read-1')
      const patchMsg = wireMessages.find(m => m.tool_call_id === 'call-patch-1')
      expect(termMsg?.content_truncated).toBe(true)
      expect(readMsg?.content_truncated).toBe(true)
      expect(patchMsg?.content_truncated).toBeUndefined()
      expect(String(patchMsg?.content ?? '')).toContain(PATCH_DIFF_TAIL)

      // A settled turn folds its calls into one "Worked for" line (532a8133ae01); open it to reach them.
      const workFold = page.locator('[data-slot="aui_turn-work-summary"] [aria-expanded]').first()
      await expect(workFold).toHaveAttribute('aria-expanded', 'false')
      await workFold.click()
      await expect(workFold).toHaveAttribute('aria-expanded', 'true')

      // Structured patch diff card stayed whole and painted without truncation.
      await expect(page.getByText(new RegExp(PATCH_DIFF_TAIL))).toBeVisible({ timeout: 15_000 })

      // Expand the generic tool activity run, then open the `Ran pytest -q` drawer.
      const runToggle = page.locator('[data-slot="tool-run-summary"] button, [data-slot="disclosure-row-toggle"]').first()
      const terminalToggle = page.locator('[data-slot="disclosure-row-toggle"]').filter({ hasText: 'pytest -q' }).first()

      if (!(await terminalToggle.isVisible().catch(() => false))) {
        await runToggle.click()
      }

      await expect(terminalToggle).toBeVisible({ timeout: 15_000 })
      await terminalToggle.click()

      const previewBar = page.locator('[data-slot="tool-output-preview-bar"]').first()
      await expect(previewBar).toBeVisible({ timeout: 15_000 })
      await expect(previewBar).toContainText(/Showing preview/i)
      await expect(page.getByText(TERMINAL_TAIL)).toHaveCount(0)

      // Clicking "Show all" fetches GET /api/sessions/{id}/messages/{rowId} and reveals the full tail.
      const showAllButton = previewBar.getByRole('button', { name: 'Show all', exact: true })
      await showAllButton.click()

      await expect.poll(() => expandedResponses.length, { timeout: 15_000 }).toBeGreaterThan(0)
      await expect(page.getByText(new RegExp(TERMINAL_TAIL))).toBeVisible({ timeout: 15_000 })
      await expect(previewBar).toHaveCount(0)
    } finally {
      await context.close()
    }
  })
})
