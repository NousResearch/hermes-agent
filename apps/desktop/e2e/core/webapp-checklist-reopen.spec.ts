import { expect, test } from '@playwright/test'

import { composer, currentSessionId, recordWebSockets, send, webappLaunchLink, withWebapp } from './harness'
import { gate } from './provider'

const task = (status: 'in_progress' | 'completed') => ({
  name: 'todo_list',
  args: { todos: [{ id: 'check', content: 'Check colors', status }] }
})

test('switching back mid-reply does not replay a finished checklist', async () => {
  const finishTask = gate()
  const finishReply = gate()

  await withWebapp('webapp-checklist-reopen', async (sandbox, provider, browser) => {
    try {
      const page = await browser.newPage({ viewport: { width: 1280, height: 900 } })
      const ws = recordWebSockets(page)
      const stack = page.locator('[data-slot="composer-status-stack"]')
      const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()
      const stop = page.locator('[data-slot="composer-root"]').getByRole('button', { name: 'Stop' })
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 180_000 })

      provider.script('U1-checklist', [
        { toolCalls: [task('in_progress')] },
        { text: ['Checking colors'], holdBeforeFinish: finishTask, toolCalls: [task('completed')] },
        { text: ['Colors ', 'verified'], holdAfterFirstChunk: finishReply }
      ])
      await send(page, 'U1-checklist check the colors', 'Enter', ws)
      await expect(stack.getByRole('button', { name: /Tasks 0\/1/ })).toBeVisible({ timeout: 60_000 })
      finishTask.open()
      const done = stack.getByRole('button', { name: /Tasks 1\/1/ })
      await expect(done).toBeVisible()
      await provider.streamStarted('U1-checklist', 2)
      await expect(done).toBeHidden({ timeout: 10_000 })
      await expect(stop).toBeVisible()

      const id = encodeURIComponent(await currentSessionId(page))
      const reopen = async () => {
        await page.evaluate(() => {
          window.location.hash = '#/'
        })
        await expect(viewport).not.toContainText('U1-checklist')
        await expect(stop).toBeHidden()
        // The cached prompt can paint before activation has restored the checklist.
        const refresh = page.waitForResponse(
          response =>
            response.status() === 200 &&
            response.url().includes(`/api/sessions/${id}/messages?`) &&
            response.url().includes('order=latest')
        )
        await page.locator('.portal-session-row', { hasText: 'U1-checklist' }).first().click()
        await refresh
        await expect(viewport).toContainText('U1-checklist')
      }

      // A retrying hidden assertion can pass before hydration or after the flash ends.
      const watch = await page.evaluateHandle(() => {
        let flashed = false
        const observer = new MutationObserver(() => {
          const panel = window.document.querySelector('[data-slot="composer-status-stack"]')

          if (panel?.textContent?.includes('Check colors')) {
            flashed = true
          }
        })
        observer.observe(window.document.body, { childList: true, subtree: true })

        return { flashed: () => flashed, stop: () => observer.disconnect() }
      })
      await reopen()
      await expect(stop).toBeVisible()
      await expect(viewport).toContainText('Colors')
      expect(await watch.evaluate(w => w.flashed()), 'while running').toBe(false)

      finishReply.open()
      await expect(viewport).toContainText('Colors verified')
      const previous = stack.getByRole('button', { name: /Previous tasks 1\/1/ })
      await expect(previous).toHaveAttribute('aria-expanded', 'false')
      await reopen()
      await expect(previous).toHaveAttribute('aria-expanded', 'false')
      expect(await watch.evaluate(w => w.flashed()), 'through turn end and idle reopen').toBe(false)
      await watch.evaluate(w => w.stop())
      await previous.click()
      await expect(stack.getByText('Check colors')).toBeVisible()
    } finally {
      finishTask.open()
      finishReply.open()
    }
  })
})
