/**
 * Below wide (< 1024px) the preview pane shows in a sheet over the chat (#176456). A page the agent
 * opens waits there as a tab: only the user opens the sheet, so it never covers their message.
 *
 * The sheet is `position: fixed`, and the live `<webview>` stays mounted outside it, placed by CSS
 * anchor. Only a real layout shows whether the two line up: a click counts when the PAGE received it.
 */

import http from 'node:http'
import type { AddressInfo } from 'node:net'

import { expect, test } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  launchCoreApp,
  recordWebSockets,
  send,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

const MARKER = 'U1-narrowsheet'

test('a page the agent opens in a narrow window waits in the closed sheet, then fills its sheet and takes clicks', async () => {
  let clicks = 0

  const server = http.createServer((req, res) => {
    if (req.url === '/click') {
      clicks += 1
      res.writeHead(204).end()

      return
    }

    res.writeHead(200, { 'Content-Type': 'text/html' })
    res.end(`<!doctype html><title>Sheet page</title>
<body style="margin:0"><button style="width:100vw;height:100vh" onclick="fetch('/click')">hello</button>`)
  })

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/`
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('narrow-preview-sheet')
  // The scripted model calls the preview tool directly instead of searching for it first.
  writeProviderHome(sandbox.hermesHome, provider.url, 'tools:\n  tool_search:\n    defer: []\n')
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
  const ws = recordWebSockets(page)

  try {
    await waitForInteractive(app, page)
    // The redesign's sheet is what is fixed; classic keeps its overlay in the layout.
    await expect(page.locator('html[data-shell="portal"]')).toHaveCount(1)
    // Below wide (1024px), so the preview shows in the sheet.
    await page.setViewportSize({ width: 961, height: 800 })
    provider.script(MARKER, [
      { toolCalls: [{ args: { action: 'open', url }, name: 'desktop_preview' }] },
      { text: ['opened'] }
    ])
    await send(page, `${MARKER} open the page`, 'Enter', ws)

    const sheet = page.locator('[data-narrow-overlay]')
    await expect(page.locator(`webview[src="${url}"]`)).toHaveCount(1)
    await expect(page.getByText('opened', { exact: true })).toBeVisible()
    await expect(sheet).toHaveCount(0)

    await page.getByRole('button', { name: 'Show right sidebar' }).click()
    await sheet.getByRole('tab', { name: 'Browser' }).click()

    // Attached, not visible: a guest laid out at 0px is the bug, and the geometry below names it.
    const guest = page.locator('[data-pane-overlay] webview')
    await expect(guest).toHaveCount(1)
    await expect(sheet).toBeVisible()

    // Polled in one evaluate: the sheet and the guest must agree in the same frame.
    await expect
      .poll(
        () =>
          page.evaluate(() => {
            const sheet = document.querySelector('[data-narrow-overlay]')!.getBoundingClientRect()
            const view = document.querySelector('[data-pane-overlay] webview')!.getBoundingClientRect()

            return {
              fillsHeight: view.height > sheet.height / 2,
              fillsWidth: view.width > sheet.width / 2,
              inside:
                view.left >= sheet.left - 1 &&
                view.right <= sheet.right + 1 &&
                view.top >= sheet.top - 1 &&
                view.bottom <= sheet.bottom + 1
            }
          }),
        { timeout: 15_000 }
      )
      .toEqual({ fillsHeight: true, fillsWidth: true, inside: true })

    const box = (await guest.boundingBox())!

    // Retried: a guest drops input until its page has painted.
    await expect(async () => {
      await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2)
      await expect.poll(() => clicks, { timeout: 1_000 }).toBeGreaterThan(0)
    }).toPass({ timeout: 30_000 })
  } finally {
    await app.close().catch(() => undefined)
    server.closeAllConnections()
    server.close()
    await provider.close()
    sandbox.cleanup()
  }
})
