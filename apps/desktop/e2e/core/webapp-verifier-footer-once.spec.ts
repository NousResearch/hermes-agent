/**
 * #158952: a turn that ends with a failed file edit carries a verifier warning under its reply. The
 * warning used to be added after the reply was saved, so the finished turn no longer matched its
 * stored row: the next transcript refresh drew the reply twice, and a reload dropped the warning.
 *
 * Real gateway, real Webapp renderer, a real `patch` that fails; only the model is scripted. Linux,
 * like the other Webapp journeys; needs `pnpm run build:webapp` and a Chromium Playwright can launch.
 */

import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import {
  composer,
  currentSessionId,
  persistedTranscript,
  recordWebSockets,
  renderedTranscript,
  send,
  webappLaunchLink,
  withWebapp
} from './harness'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

const U = (n: number) => `U${n}-footer${nonce}`
const A = (n: number) => `A${n}-footer${nonce}`
const AI = (n: number) => `A${n}i-footer${nonce}`
const WARNING = 'File-mutation verifier'

const words = (marker: string, ...rest: string[]) => [`${marker} `, ...rest.map(word => `${word} `)]

/** How often the thread shows the reply and its warning. */
async function shown(page: Page): Promise<{ reply: number; warning: number }> {
  const { fullText } = await renderedTranscript(page)

  return { reply: fullText.split(A(1)).length - 1, warning: fullText.split(WARNING).length - 1 }
}

test('a reply with a failed-edit warning is drawn once and keeps the warning', async () => {
  test.setTimeout(300_000)

  await withWebapp('webapp-verifier-footer', async (sandbox, provider, browser) => {
    const notes = path.join(sandbox.home, 'notes.md')
    fs.writeFileSync(notes, 'unchanged\n')

    const page = await (await browser.newContext({ viewport: { width: 1280, height: 900 } })).newPage()
    const ws = recordWebSockets(page)
    const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()
    const once = { reply: 1, warning: 1 }
    let sessionId = ''

    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 180_000 })

    await test.step('the turn ends with a failed edit', async () => {
      provider.script(U(1), [
        {
          text: words(AI(1), 'editing'),
          toolCalls: [{ name: 'patch', args: { mode: 'replace', path: notes, old_string: 'absent', new_string: 'x' } }]
        },
        { text: words(A(1), 'both', 'edits', 'are', 'done') }
      ])
      await send(page, `${U(1)} edit the notes`, 'Enter', ws)
      await expect(viewport).toContainText(WARNING, { timeout: 120_000 })
      sessionId = await currentSessionId(page)
    })

    await test.step('the transcript refresh after the turn keeps one reply', async () => {
      const refreshed = page.waitForResponse(
        response => response.url().includes(`/api/sessions/${sessionId}/messages`) && response.ok(),
        { timeout: 60_000 }
      )

      await page.evaluate(() => window.dispatchEvent(new Event('focus')))
      await (await refreshed).finished()
      await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))))
      expect(await shown(page)).toEqual(once)

      const delivered = ws.events.filter(event => event.type === 'message.complete').at(-1)?.payload?.text
      const stored = (await persistedTranscript(page, sessionId)).filter(message => message.role === 'assistant').at(-1)
      expect(stored?.content).toBe(delivered)
    })

    await test.step('a reload keeps the warning', async () => {
      await page.reload()
      await expect(viewport).toContainText(A(1), { timeout: 120_000 })
      await expect.poll(() => shown(page), { timeout: 30_000 }).toEqual(once)
    })

    await test.step('the model gets its own words back, without the warning', async () => {
      provider.script(U(2), [{ text: words(A(2), 'next') }])
      await send(page, `${U(2)} carry on`, 'Enter', ws)
      await expect(viewport).toContainText(A(2), { timeout: 120_000 })

      const sent = JSON.stringify(provider.completions.find(c => c.marker === U(2))?.body.messages)
      expect(sent).toContain(A(1))
      expect(sent).not.toContain(WARNING)
    })
  })
})
