import { expect, test } from '@playwright/test'

import { composer, recordWebSockets, send, storedSessionForMarker, webappLaunchLink, withWebapp } from './harness'
import { gate } from './provider'

test('Updated keeps the selected question in place through background tool rounds', async () => {
  const rounds = [gate(), gate()]
  const finish = gate()

  await withWebapp('sidebar-order', async (sandbox, provider, browser) => {
    try {
      const page = await browser.newPage({ viewport: { width: 1280, height: 900 } })
      const ws = recordWebSockets(page)

      const rows = page.locator('.portal-agent-sessions .portal-session-row')
      const background = rows.filter({ hasText: 'U1-tasks' })
      const question = rows.filter({ hasText: 'U2-question' })
      const order = () => rows.locator('[data-slot="session-title"]').allTextContents()

      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      provider.script('U1-tasks', [
        ...rounds.map((holdBeforeFinish, i) => ({
          text: [`Round ${i}`],
          toolCalls: [
            { name: 'todo_list', args: { todos: [{ id: `item-${i}`, content: `Task ${i}`, status: 'pending' }] } }
          ],
          holdBeforeFinish
        })),
        { text: ['Tasks ', 'finished.'], holdAfterFirstChunk: finish }
      ])
      await send(page, 'U1-tasks work in the background', 'Enter', ws)
      await provider.streamStarted('U1-tasks')
      await expect(background).toBeVisible()
      const id = storedSessionForMarker(sandbox, 'default', 'U1-tasks')
      expect(id).toBeTruthy()
      await page.getByRole('button', { name: 'New chat', exact: true }).click()
      provider.script('U2-question', [
        {
          toolCalls: [
            { name: 'clarify', args: { questions: [{ question: 'Where next?', choices: ['Here', 'There'] }] } }
          ]
        },
        { text: ['Noted.'] }
      ])
      await send(page, 'U2-question ask me', 'Enter', ws)
      const waiting = question.locator('.portal-row-mark[data-state="needs-input"]')
      await expect(waiting).toBeVisible()
      await expect(question).toHaveAttribute('aria-current', 'page')
      await expect(rows.first()).toContainText('U2-question')
      const initial = await order()

      for (const [i, round] of rounds.entries()) {
        // Wait for the renderer's throttled list refresh, not just the provider's next request.
        const refreshed = page.waitForResponse(
          async response =>
            response.ok() &&
            new URL(response.url()).pathname === `/api/sessions/${id}` &&
            (await response.json()).tool_call_count >= i + 1
        )
        round.open()
        await provider.streamStarted('U1-tasks', i + 1)
        await refreshed
        await page.evaluate(
          () => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
        )
        await expect(waiting).toBeVisible()
        await expect(question).toHaveAttribute('aria-current', 'page')
        expect.soft(await order()).toEqual(initial)
      }
      finish.open()
      await expect(rows.first()).toContainText('U1-tasks')
    } finally {
      for (const round of rounds) {
        round.open()
      }

      finish.open()
    }
  })
})
