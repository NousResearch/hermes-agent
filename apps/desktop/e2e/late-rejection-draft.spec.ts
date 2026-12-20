import { setupMockBackend, waitForAppReady } from './fixtures'
import { allowErrorBanners, expect, test } from './test'

test('a late rejected send preserves the next draft in Desktop', async ({}, testInfo) => {
  test.setTimeout(180_000)
  allowErrorBanners()
  const fixture = await setupMockBackend()

  try {
    await waitForAppReady(fixture, 120_000)
    const { page } = fixture
    // Keep the real Electron renderer, session creation and gateway connection.
    // Hold only this send and deliver its RPC refusal after the next draft is typed.
    await page.evaluate(() => {
      const original = WebSocket.prototype.send

      WebSocket.prototype.send = function (data) {
        if (typeof data === 'string') {
          const message: unknown = JSON.parse(data)

          if (
            message &&
            typeof message === 'object' &&
            'method' in message &&
            message.method === 'prompt.submit' &&
            'id' in message
          ) {
            WebSocket.prototype.send = original
            const socket = this
            Object.assign(window, {
              rejectHeldPrompt: () =>
                socket.dispatchEvent(new MessageEvent('message', {
                  data: JSON.stringify({
                    jsonrpc: '2.0',
                    id: message.id,
                    error: { code: -32000, message: 'Controlled late rejection for draft regression' }
                  })
                }))
            })

            return
          }
        }

        return original.call(this, data)
      }
    })
    const composer = page.locator('[data-slot="composer-rich-input"]')
    await composer.fill('First message awaiting acknowledgement')
    await composer.press('Enter')
    await page.waitForFunction(() => 'rejectHeldPrompt' in window)
    await expect(composer).toHaveText('')
    await composer.fill('Second draft must survive')
    await page.evaluate(() => {
      if ('rejectHeldPrompt' in window && typeof window.rejectHeldPrompt === 'function') {
        window.rejectHeldPrompt()
      } else {
        throw new Error('No held prompt to reject')
      }
    })
    // A background notice (for example low disk space) can collapse the refusal.
    await expect(async () => {
      const expand = page.getByRole('button', { name: /^Show \d+ more notification/ })

      if (await expand.isVisible()) {
        await expand.click()
      }

      await expect(page.getByText('Controlled late rejection for draft regression', { exact: false }).first()).toBeVisible()
    }).toPass({ timeout: 20_000 })
    await expect(composer).toHaveText('Second draft must survive')
    await page.screenshot({ path: testInfo.outputPath('late-rejection-preserved-draft.png') })
  } finally {
    await fixture.cleanup()
  }
})
