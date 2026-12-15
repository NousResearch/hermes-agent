import { setupDeadBackend } from './fixtures'
import { expect, test } from './test'

test('Dock activation returns from HUD mode to the primary window', async () => {
  // The window lifecycle runs entirely in Electron, even with the backend offline.
  const fixture = await setupDeadBackend({ fakeError: true })
  const { app, page } = fixture

  try {
    const primary = await app.browserWindow(page)
    const primaryVisible = () => primary.evaluate(win => win.isVisible())
    await expect.poll(primaryVisible, { timeout: 20000 }).toBe(true)

    const hudOpened = app.waitForEvent('window', win => new URL(win.url()).searchParams.get('win') === 'hud')

    await page.evaluate(() => {
      const desktop = (window as unknown as { hermesDesktop: { hud: { open(): Promise<unknown> } } }).hermesDesktop

      return desktop.hud.open()
    })
    const hud = await hudOpened
    await expect.poll(primaryVisible).toBe(false)

    await app.evaluate(({ app }) => app.emit('activate'))
    await expect.poll(primaryVisible).toBe(true)
    await expect.poll(() => hud.isClosed()).toBe(true)
  } finally {
    await fixture.cleanup()
  }
})
