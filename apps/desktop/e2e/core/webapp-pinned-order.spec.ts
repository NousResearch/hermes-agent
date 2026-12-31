import { expect, test } from '@playwright/test'

import { send, webappLaunchLink, withWebapp } from './harness'

test('Pinned can follow activity and return to the saved manual order', async () => {
  await withWebapp('pinned-order', async (sandbox, provider, browser) => {
    const page = await browser.newPage()
    const pinned = page.locator('[data-slot="pinned-section"]')
    const titles = pinned.locator('[data-slot="session-title"]')
    const order = pinned.getByRole('button', { name: 'Ordering' })
    const choose = async (name: string) => {
      await order.click()
      await page.getByRole('menuitemradio', { name }).click()
    }
    const addPin = async (marker: string, reply: string) => {
      provider.script(marker, [{ text: [reply] }])
      await send(page, marker)
      await expect(page.getByText(reply, { exact: true })).toBeVisible()
      await page.locator('.portal-session-row[aria-current="page"]').click({ button: 'right' })
      await page.getByRole('menuitem', { name: 'Pin', exact: true }).click()
      await expect(pinned.getByText(marker, { exact: true })).toBeVisible()
    }

    await page.goto(webappLaunchLink(sandbox))
    await addPin('U1-notes', 'Notes saved.')
    await page.getByRole('button', { name: 'New chat', exact: true }).click()
    await addPin('U2-tasks', 'Tasks saved.')
    await expect(titles).toHaveText(['U1-notes', 'U2-tasks'])

    await expect(order).toBeVisible()
    await choose('Updated')
    await expect(titles).toHaveText(['U2-tasks', 'U1-notes'])
    await choose('Manual')
    await expect(titles).toHaveText(['U1-notes', 'U2-tasks'])
    await choose('Updated')
    await page.reload()
    await expect(titles).toHaveText(['U2-tasks', 'U1-notes'])

    await pinned.getByText('U1-notes', { exact: true }).click()
    await expect(page.getByText('Notes saved.', { exact: true })).toBeVisible()
    provider.script('U3-edit', [{ text: ['Changes saved.'] }])
    await send(page, 'U3-edit')
    await expect(page.getByText('Changes saved.', { exact: true })).toBeVisible()
    await expect(titles).toHaveText(['U1-notes', 'U2-tasks'])
  })
})
