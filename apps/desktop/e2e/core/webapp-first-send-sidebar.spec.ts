import { expect, test } from '@playwright/test'

import { composer, currentSessionId, hermesCli, webappLaunchLink, withWebapp } from './harness'
import { gate } from './provider'

/** `session.create` stores a chat and announces it before `prompt.submit` stores the first message,
 *  so the sidebar can read the chat's row while it still has none. */
test('a new chat stays in the sidebar when its row is read before the first message is stored', async () => {
  await withWebapp('first-send', async (sandbox, provider, browser) => {
    const page = await browser.newPage()
    const submit = gate()
    const deliver = gate()
    const marker = 'U2-firstsend'
    let announced = false
    let delivered = false
    provider.script('U1-earlier', [{ text: ['Packing list drafted.'] }])
    provider.script(marker, [{ text: ['Notes read.'] }])

    await page.routeWebSocket(/\/api\/ws/, client => {
      const server = client.connectToServer()
      server.onMessage(raw => {
        announced ||= JSON.parse(String(raw)).params?.type === 'sessions.changed'
        client.send(raw)
      })
      client.onMessage(async raw => {
        const { method } = JSON.parse(String(raw))

        if (method === 'prompt.submit' && String(raw).includes(marker)) {
          await submit.opened
        }

        server.send(raw)
      })
    })

    await page.goto(webappLaunchLink(sandbox))
    await composer(page).fill('U1-earlier Draft a packing list')
    await page.locator('.portal-composer-send').click()
    const reply = page.getByText('Packing list drafted.', { exact: true })
    await expect(reply).toBeVisible()

    // A new gateway announces only what changes after its first look at the chats, so a chat created
    // before that is never announced. Change one until a notice arrives.
    const earlier = await currentSessionId(page)
    let renames = 0
    await expect
      .poll(
        () => {
          hermesCli(sandbox, ['sessions', 'rename', earlier, `Packing list ${++renames}`])

          return announced
        },
        { message: 'the gateway announces chat changes' }
      )
      .toBe(true)

    // Hold the empty row's reply until the chat is on screen, so the read always lands on a listed chat.
    await page.route(/\/api\/sessions\/[^/?]+(\?|$)/, async route => {
      const response = await route.fetch()
      const empty = response.ok() && (await response.json()).message_count === 0

      if (empty) {
        await deliver.opened
      }

      await route.fulfill({ response })
      delivered ||= empty
    })

    const row = page.locator('.portal-session-row[aria-current="page"]', { hasText: marker })
    const tab = page.getByRole('tab', { selected: true }).filter({ hasText: marker })

    try {
      await page.getByRole('button', { name: 'New chat' }).first().click()
      await expect(reply).toBeHidden()
      await composer(page).fill(`${marker} Review my notes`)
      await page.locator('.portal-composer-send').click()
      await expect(row).toBeVisible()
      await expect(tab).toBeVisible()

      deliver.open()
      await expect
        .poll(() => delivered, { intervals: [50], message: 'the sidebar reads the chat while it has no message' })
        .toBe(true)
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
