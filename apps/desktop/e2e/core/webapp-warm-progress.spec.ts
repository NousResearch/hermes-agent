import { expect, test } from '@playwright/test'

import { composer, currentSessionId, recordWebSockets, send, webappLaunchLink, withWebapp } from './harness'
import { gate } from './provider'

test('a warm switch shows the incoming goal and tasks with the selected chat', async () => {
  const finish = gate()

  await withWebapp('webapp-warm-progress', async (sandbox, provider, browser) => {
    try {
      const page = await browser.newPage({ viewport: { width: 1280, height: 900 } })
      const ws = recordWebSockets(page)

      const stack = page.locator('[data-slot="composer-status-stack"]')
      const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()
      const input = composer(page)
      provider.script('U1-seed', [{ text: ['Ready to check'] }])
      provider.script('U2-colors', [
        {
          toolCalls: [
            {
              name: 'todo_list',
              args: { todos: [{ id: 'contrast', content: 'Check contrast', status: 'in_progress' }] }
            }
          ]
        },
        { text: ['Checking ', 'contrast'], holdAfterFirstChunk: finish }
      ])
      await page.goto(webappLaunchLink(sandbox))
      await expect(input).toBeVisible({ timeout: 180_000 })
      await send(page, 'U1-seed start the audit', 'Enter', ws)
      await expect(viewport).toContainText('Ready to check', { timeout: 60_000 })
      await input.click()
      await input.fill('/goal U2-colors check accessibility')
      await input.press('Escape')
      await input.press('Enter')
      await expect(stack.locator('[data-slot="session-control-goal"]')).toBeVisible({ timeout: 30_000 })
      await expect(stack.getByRole('button', { name: /Tasks 0\/1/ })).toBeVisible({ timeout: 30_000 })
      // The plan opens on the task being worked on, never on the whole checklist.
      await expect(stack.getByRole('button', { name: /Tasks 0\/1/ })).toHaveAttribute('aria-expanded', 'false')

      const id = await currentSessionId(page)
      await page.evaluate(() => {
        window.location.hash = '#/'
      })
      await expect(viewport).not.toContainText('U1-seed')
      await expect(stack).toBeHidden()
      // A retrying assertion alone misses a blank stack on the first selected render.
      const first = await page.evaluateHandle(session => {
        let initial: string | undefined
        const observer = new MutationObserver(() => {
          const selected = document.querySelector('.portal-session-row[aria-current="page"]')
          if (location.hash.includes(session) && selected?.textContent?.includes('U1-seed')) {
            initial = document.querySelector('[data-slot="composer-status-stack"]')?.textContent ?? ''
            observer.disconnect()
          }
        })
        observer.observe(document.body, { attributeFilter: ['aria-current'], childList: true, subtree: true })
        return () => initial
      }, id)
      await page.locator('.portal-session-row', { hasText: 'U1-seed' }).first().click()
      await expect(stack.getByRole('button', { name: /Goal active/ })).toBeVisible()
      await expect(stack.getByText('Check contrast')).toBeVisible()
      await expect(viewport).toContainText('U1-seed')
      await expect(stack.getByRole('button', { name: /Tasks 0\/1/ })).toBeVisible()
      await expect(stack.getByRole('button', { name: /Goal active/ })).toHaveCount(1)
      const initial = await first.evaluate(read => read())

      expect(initial).toContain('Goal active')
      expect(initial).toContain('Check contrast')
    } finally {
      finish.open()
    }
  })
})
