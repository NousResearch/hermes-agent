import { expect, test } from '@playwright/test'

import { composer, webappLaunchLink, withWebapp } from './harness'

test('Webapp keeps the saved background until the theme takes over on reload', async () => {
  await withWebapp('webapp-boot-paint', async (sandbox, _provider, browser) => {
    const page = await browser.newPage({ colorScheme: 'dark' })
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible()

    const themed = await page.evaluate(() => getComputedStyle(document.body).backgroundColor)
    // Seed the incoming document so a late theme update on the old page can't overwrite it.
    await page.addInitScript(() => localStorage.setItem('hermes-boot-background', '#142536'))

    // Let the stylesheet paint, but keep the module graph from applying the theme.
    let release!: () => void
    const held = new Promise<void>(resolve => {
      release = resolve
    })
    await page.route('**/assets/main-*.js', async route => {
      await held
      await route.continue()
    })

    try {
      await page.reload({ waitUntil: 'commit' })
      await page.waitForFunction(
        () => document.body && getComputedStyle(document.body).getPropertyValue('--ui-chat-surface-background')
      )
      const boot = await page.evaluate(() => ({
        background: getComputedStyle(document.body).backgroundColor,
        mode: document.documentElement.dataset.hermesMode
      }))
      expect(boot.mode).toBeUndefined()
      expect(boot.background).toBe('rgb(20, 37, 54)')
    } finally {
      release()
    }

    await expect(composer(page)).toBeVisible()
    await expect(page.locator('body')).toHaveCSS('background-color', themed)
  })
})
