import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { composer, currentSessionId, recordWebSockets, send, webappLaunchLink, withWebapp } from './harness'
import { shellQuote } from './process-census'
import { gate } from './provider'

test('a live worker survives reload without showing its arguments or retaining a finished tool', async () => {
  await withWebapp('worker-progress', async (sandbox, provider, browser) => {
    fs.appendFileSync(path.join(sandbox.hermesHome, 'config.yaml'), '\ndelegation:\n  gateway_mode: inline\n')
    const page = await browser.newPage({ viewport: { width: 1280, height: 860 } })
    const ws = recordWebSockets(page)
    const started = path.join(sandbox.root, 'private-argument')
    const release = path.join(sandbox.root, 'release')
    const reply = gate()
    const command = `touch ${shellQuote(started)}; for i in $(seq 1 900); do test -f ${shellQuote(release)} && break; sleep 0.1; done`
    const stack = page.locator('[data-slot="composer-subagents"]:visible')
    const trigger = stack.locator('.status-section-trigger')
    const worker = stack.locator('[data-slot="status-row"]').filter({ hasText: 'Check local work' })

    async function checkWorker() {
      await expect(trigger).toBeVisible()
      if ((await trigger.getAttribute('aria-expanded')) !== 'true') {
        await trigger.click()
      }

      await expect(worker).toContainText('Terminal')
      await expect(worker).toContainText('updated')
      await expect(worker.locator('[data-slot="activity-timer"]')).toBeVisible()
      await expect(worker).not.toContainText('private-argument')
    }

    provider.script('U1-progress', [
      { toolCalls: [{ name: 'delegate_task', args: { tasks: [{ goal: 'Check local work' }] } }] },
      { text: ['Parent finished.'] }
    ])
    // The child relay flushes a progress summary as the fifth tool starts.
    provider.scriptPrompt('worker', 'Check local work', [
      { toolCalls: [1, 2, 3, 4].map(i => ({ name: 'terminal', args: { command: `printf ${i}` } })) },
      { toolCalls: [{ name: 'terminal', args: { command } }] },
      { text: ['Checking.', ' Finished.'], holdAfterFirstChunk: reply }
    ])

    try {
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible()
      await send(page, 'U1-progress run the check', 'Enter', ws)
      await expect.poll(() => fs.existsSync(started)).toBe(true)
      await expect.poll(() => currentSessionId(page)).not.toBe('')
      const session = await currentSessionId(page)
      const requests = provider.completions.length
      await expect
        .poll(() => ws.events.some(e => e.type === 'subagent.progress' && e.payload?.tool_count === 5))
        .toBe(true)
      await expect(trigger).toHaveAttribute('aria-expanded', 'false')
      await checkWorker()
      await page.reload()
      await expect(composer(page)).toBeVisible()
      await expect.poll(() => currentSessionId(page)).toBe(session)
      await expect(page.locator('[data-slot="composer-root"]').getByRole('button', { name: 'Stop' })).toBeVisible()
      await checkWorker()
      expect(provider.completions).toHaveLength(requests)

      fs.writeFileSync(release, '')
      await provider.streamStarted('worker', 2)
      await expect(worker).toContainText('Running')
      await expect(worker).not.toContainText('Terminal')
      reply.open()
      await expect(page.getByText('Parent finished.', { exact: true }).first()).toBeVisible()
      await expect(stack).toHaveCount(0)
    } finally {
      fs.writeFileSync(release, '')
      reply.open()
    }
  })
})
