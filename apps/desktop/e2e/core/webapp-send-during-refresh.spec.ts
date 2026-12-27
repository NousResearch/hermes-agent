/** A prompt sent while the chat re-reads its history shows once: the page read back already holds the stored prompt,
 *  and mid-turn only the submission id ties it to the bubble the send drew (HADESK-540). */
import * as path from 'node:path'
import { DatabaseSync } from 'node:sqlite'

import { expect, test } from '@playwright/test'

import {
  composer,
  currentSessionId,
  recordWebSockets,
  renderedTranscript,
  send,
  webappLaunchLink,
  withWebapp
} from './harness'
import { gate } from './provider'

const nonce = Math.random().toString(36).slice(2, 8).padEnd(4, 'q')
const U = (n: number) => `U${n}-sendrefresh${nonce}`
const A = (n: number) => `A${n}-sendrefresh${nonce}`

function storedPrompts(hermesHome: string, marker: string): number {
  const db = new DatabaseSync(path.join(hermesHome, 'state.db'), { readOnly: true })

  try {
    const row = db
      .prepare("SELECT count(*) AS n FROM messages WHERE role = 'user' AND content LIKE ?")
      .get(`%${marker}%`) as { n: number }

    return Number(row.n)
  } catch {
    return 0
  } finally {
    db.close()
  }
}

test('a prompt sent while the chat refreshes is drawn once while its turn runs', async () => {
  test.setTimeout(300_000)
  const reply = gate()
  const historyRead = gate()

  await withWebapp('webapp-send-refresh', async (sandbox, provider, browser) => {
    try {
      const page = await (await browser.newContext({ viewport: { width: 1280, height: 900 } })).newPage()
      const ws = recordWebSockets(page)
      const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()

      const promptBubbles = async () =>
        (await renderedTranscript(page)).bubbles.filter(({ role, text }) => role === 'user' && text.includes(U(2)))
          .length

      provider.script(U(1), [{ text: [`${A(1)} done`] }])
      provider.script(U(2), [{ text: [`${A(2)} `, 'finished'], holdAfterFirstChunk: reply }])

      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 180_000 })
      await send(page, `${U(1)} first`, 'Enter', ws)
      await expect(viewport).toContainText(`${A(1)} done`, { timeout: 60_000 })
      const sessionId = await currentSessionId(page)

      let held = 0
      let answered = 0
      await page.route(
        url =>
          url.pathname.endsWith(`/api/sessions/${sessionId}/messages`) && url.searchParams.get('order') === 'latest',
        async route => {
          held += 1
          await historyRead.opened
          await route.fulfill({ response: await route.fetch() })
          answered += 1
        }
      )

      await page.evaluate(() => {
        window.location.hash = '#/'
      })
      await expect(viewport).not.toContainText(A(1))
      await page.evaluate(id => {
        window.location.hash = `#/${encodeURIComponent(id)}`
      }, sessionId)
      await expect(viewport).toContainText(`${A(1)} done`, { timeout: 30_000 })
      await expect.poll(() => held, { timeout: 30_000 }).toBeGreaterThan(0)

      await send(page, `${U(2)} second`, 'Enter', ws)
      await expect(viewport).toContainText(A(2), { timeout: 60_000 })
      await expect.poll(() => storedPrompts(sandbox.hermesHome, U(2)), { timeout: 30_000 }).toBe(1)
      expect(await promptBubbles()).toBe(1)

      historyRead.open()
      await expect.poll(() => answered, { timeout: 30_000 }).toBe(held)

      // The refresh paints after the response; the turn is still held, so a second bubble would stay up.
      for (let sample = 0; sample < 10; sample += 1) {
        expect(await promptBubbles(), `prompt bubbles, sample ${sample}`).toBe(1)
        await page.waitForTimeout(200)
      }

      reply.open()
      await expect(viewport).toContainText(`${A(2)} finished`, { timeout: 60_000 })
      expect(await promptBubbles()).toBe(1)
    } finally {
      historyRead.open()
      reply.open()
    }
  })
})
