import { appendFileSync, mkdirSync } from 'node:fs'
import { join } from 'node:path'

import { expect, test } from '@playwright/test'

import { coreAppEnv, createCoreSandbox, launchCoreApp, waitForInteractive, writeProviderHome } from './harness'
import { startScriptedProvider } from './provider'

test('System logs open at the tail and jump within the log before and after resizing', async () => {
  const sandbox = createCoreSandbox('settings-logs')
  const provider = await startScriptedProvider()
  // Keep gateway startup messages from pushing the first fixture line out of the 200-line tail.
  writeProviderHome(sandbox.hermesHome, provider.url, 'logging:\n  level: CRITICAL\n')
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))

  try {
    await waitForInteractive(app, page)
    await page.evaluate(() => (location.hash = '/settings?tab=system'))
    const logs = page.locator('#logs')
    const summary = logs.locator('summary')
    await expect(summary).toBeVisible()

    const dir = join(sandbox.hermesHome, 'logs')
    mkdirSync(dir, { recursive: true })
    const lines = Array.from({ length: 200 }, (_, i) => `Synthetic log line ${i + 1}\n`)
    appendFileSync(join(dir, 'agent.log'), lines.join(''))
    await summary.click()

    const pane = logs.locator('[data-selectable-text]')
    const first = pane.getByText('Synthetic log line 1', { exact: true })
    const last = pane.getByText('Synthetic log line 200', { exact: true })
    await expect(first).toBeAttached()
    await expect(last).toBeAttached()
    await pane.scrollIntoViewIfNeeded()
    await expect.poll(() => pane.evaluate(el => el.scrollHeight > el.clientHeight), { timeout: 5000 }).toBe(true)
    await expect(last).toBeInViewport({ ratio: 1 })

    const checkJumps = async () => {
      await logs.getByRole('button', { name: 'Top of log' }).click()
      await expect(first).toBeInViewport({ ratio: 1 })
      await logs.getByRole('button', { name: 'Bottom of log' }).click()
      await expect(last).toBeInViewport({ ratio: 1 })
    }

    await checkJumps()
    const windowHandle = await app.browserWindow(page)
    await windowHandle.evaluate(win => win.setContentSize(960, 680))
    await expect.poll(() => page.evaluate(() => window.innerWidth)).toBe(960)
    await pane.scrollIntoViewIfNeeded()
    await checkJumps()
  } finally {
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})
