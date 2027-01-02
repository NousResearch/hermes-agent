/**
 * The Copy action on a sent prompt, through the real OS clipboard: the exact
 * prompt text lands there, and the click never reaches the bubble, which opens
 * the edit composer. The actions sit beside the bubble, so a prompt that fills
 * its column must still leave them on screen in a narrow window.
 */

import { expect, test } from '@playwright/test'

import { coreAppEnv, createCoreSandbox, launchCoreApp, send, waitForInteractive, writeProviderHome } from './harness'
import { startScriptedProvider } from './provider'

interface ClipboardBridge {
  readClipboard: () => Promise<string>
  writeClipboard: (text: string) => Promise<boolean>
}

// The scripted provider keys a turn by a `U<n>-<id>` marker in the prompt.
const PROMPT = `U1-promptcopy copy this \`verbatim\` 한글${' and wrap it over several lines'.repeat(6)}`
const REPLY = 'A1-promptcopy'
const SENTINEL = 'clipboard-before-prompt-copy'

test('copies a sent prompt verbatim without opening the edit composer', async () => {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('prompt-copy')
  writeProviderHome(sandbox.hermesHome, provider.url)
  provider.script('U1-promptcopy', [{ text: [REPLY] }])

  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))

  const readClipboard = () =>
    page.evaluate(() => (window as unknown as { hermesDesktop: ClipboardBridge }).hermesDesktop.readClipboard())

  try {
    await waitForInteractive(app, page)
    await send(page, PROMPT)
    await expect(page.getByText(REPLY)).toBeVisible()

    const prompt = page.locator('[data-slot="aui_user-message-root"]').filter({ visible: true }).first()

    for (const width of [1400, 640, 480]) {
      await test.step(`${width}px window`, async () => {
        await app.evaluate(
          ({ BrowserWindow }, w) => BrowserWindow.getAllWindows()[0]?.setBounds({ x: 0, y: 0, width: w, height: 900 }),
          width
        )
        await expect.poll(() => page.evaluate(() => window.innerWidth), { message: 'the window resized' }).toBe(width)

        // Seen on the clipboard before the click, so a stale match cannot pass.
        await page.evaluate(
          text => (window as unknown as { hermesDesktop: ClipboardBridge }).hermesDesktop.writeClipboard(text),
          SENTINEL
        )
        await expect.poll(readClipboard).toBe(SENTINEL)

        await prompt.hover()
        await prompt.getByRole('button', { name: /^(Copy|Copied)$/ }).click({ timeout: 15_000 })

        await expect.poll(readClipboard).toBe(PROMPT)
        await expect(page.locator('[data-slot="aui_edit-composer-root"]')).toHaveCount(0)
      })
    }
  } finally {
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})
