import { execFileSync } from 'node:child_process'

import { expect, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'
import { gate } from './provider'

function seedIdleChats(env: Record<string, string>) {
  const script = `
from gateway.owner_identity import host_owner_subject
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.conversation.usage import TokenCounts, UsageDelta
from persistence_assembly import open_persistence, profile_scope

with open_persistence(profile_scope()) as db:
    for sid, title, size in [("small", "Short notes", 1000), ("large", "Project notes", 30000)]:
        db.sessions.create(NewSession(session_id=sid, source="desktop", model="mock-model",
                                      user_id=host_owner_subject(), system_prompt="note" * size))
        db.sessions.set_title(sid, title)
        db.messages.append_batch(sid, [
            NewMessage.from_live({"role": "user", "content": "Review the notes"}),
            NewMessage.from_live({"role": "assistant", "content": title + " reviewed."}),
        ])
    db.usage.queue_usage("large", UsageDelta(tokens=TokenCounts(input_tokens=1900000, output_tokens=100000)))
`
  execFileSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', script], { cwd: REPO_ROOT, env, timeout: 60_000 })
}

test('switching to an idle chat never flashes cumulative tokens in its context meter', async () => {
  await withWebapp('meter', async (sandbox, _provider, browser) => {
    seedIdleChats(coreAppEnv(sandbox))
    seedUiPreferences(sandbox.hermesHome, { 'hermes.desktop.statusbarHidden.v2': '[]' })
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
    const rows = page.locator('.portal-session-row')
    const meter = '[data-status-item="context-usage"]'
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible()
    await rows.filter({ hasText: 'Short notes' }).click()
    await expect(page.locator(meter)).toContainText('%')

    const samples = await page.evaluateHandle(selector => {
      const labels = new Set<string>()
      const observer = new MutationObserver(() => {
        const text = window.document.querySelector(selector)?.textContent

        if (text) {
          labels.add(text)
        }
      })
      observer.observe(window.document.body, { childList: true, subtree: true, characterData: true })

      return { labels, observer }
    }, meter)

    await rows.filter({ hasText: 'Project notes' }).click()
    await expect(page.getByText('Project notes reviewed.', { exact: true })).toBeVisible()
    await expect(page.locator(meter)).toContainText(/~\d{2}%/)
    const labels = await samples.evaluate(({ labels, observer }) => {
      observer.disconnect()

      return [...labels]
    })

    expect(labels).toContainEqual(expect.stringMatching(/~\d{2}%/))
    expect(labels.join(' ')).not.toContain('2M')
  })
})

test('a painted chat waits for its send target without flashing Retry', async () => {
  await withWebapp('switch', async (sandbox, _provider, browser) => {
    seedIdleChats(coreAppEnv(sandbox))
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
    const resume = gate()
    let held = false

    // Let the real history paint, but keep the destination runtime unbound.
    await page.routeWebSocket(/\/api\/ws/, client => {
      const server = client.connectToServer()
      client.onMessage(async raw => {
        const frame = JSON.parse(String(raw))

        if (frame.method === 'session.resume' && frame.params?.session_id === 'large') {
          held = true
          await resume.opened
        }
        server.send(raw)
      })
    })

    await page.goto(webappLaunchLink(sandbox))
    const rows = page.locator('.portal-session-row')
    await rows.filter({ hasText: 'Short notes' }).click()
    await expect(page.getByText('Short notes reviewed.', { exact: true })).toBeVisible()
    await rows.filter({ hasText: 'Project notes' }).click()
    const send = page.locator('.portal-composer-send')

    try {
      await expect.poll(() => held).toBe(true)
      await expect(page.getByText('Project notes reviewed.', { exact: true })).toBeVisible()
      await composer(page).fill('Keep this draft')
      await expect(send).toBeDisabled()
      expect(await page.locator('[data-slot="composer-connection-notice"]').count()).toBe(0)
    } finally {
      resume.open()
    }
    await expect(send).toBeEnabled()
    await expect(composer(page)).toHaveText('Keep this draft')
  })
})
