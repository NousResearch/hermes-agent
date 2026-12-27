import { expect, test } from '@playwright/test'

import { composer, webappLaunchLink, withWebapp } from './harness'
import { gate } from './provider'

/** `session.create` stores a chat and announces it before `prompt.submit` stores the first message,
 *  so the sidebar can read the chat's row while it still has none. */
test('a new chat stays in the sidebar when its row is read before the first message is stored', async () => {
  await withWebapp('first-send', async (sandbox, provider, browser) => {
    const page = await browser.newPage()
    const submit = gate()
    const deliver = gate()
    const marker = 'U1-firstsend'
    provider.script(marker, [{ text: ['Notes read.'] }])

    await page.routeWebSocket(/\/api\/ws/, client => {
      const server = client.connectToServer()
      client.onMessage(async raw => {
        if (JSON.parse(String(raw)).method === 'prompt.submit') {
          await submit.opened
        }

        server.send(raw)
      })
    })

    // Hold the empty row's reply until the chat is on screen, so the read always lands on a listed chat.
    const emptyRead = new Promise<void>(resolve => {
      void page.route(/\/api\/sessions\/[^/?]+(\?|$)/, async route => {
        const response = await route.fetch()
        const empty = response.ok() && (await response.json()).message_count === 0

        if (empty) {
          await deliver.opened
        }

        await route.fulfill({ response })

        if (empty) {
          resolve()
        }
      })
    })

    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible()

    const row = page.locator('.portal-session-row[aria-current="page"]', { hasText: marker })
    const tab = page.getByRole('tab', { selected: true }).filter({ hasText: marker })

    try {
      await composer(page).fill(`${marker} Review my notes`)
      await page.locator('.portal-composer-send').click()
      await expect(row).toBeVisible()
      await expect(tab).toBeVisible()

      deliver.open()
      await emptyRead
      await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))))

      // Read once: a later refresh lists the chat again and would hide the gap from a retry.
      expect({ row: await row.isVisible(), tab: await tab.isVisible() }).toEqual({ row: true, tab: true })
    } finally {
      deliver.open()
      submit.open()
    }

    await expect(page.getByText('Notes read.', { exact: true })).toBeVisible()
    await expect(row).toBeVisible()
  })
})
