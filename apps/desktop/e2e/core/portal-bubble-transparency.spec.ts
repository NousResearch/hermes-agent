import { expect, type Locator, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { coreAppEnv, createCoreSandbox, launchCoreApp, send, waitForInteractive, writeProviderHome } from './harness'
import { startScriptedProvider } from './provider'

async function bubbleOpacity(bubble: Locator) {
  return bubble.evaluate(element => {
    const context = new OffscreenCanvas(1, 1).getContext('2d')!
    const alpha = (color: string) => {
      context.clearRect(0, 0, 1, 1)
      context.fillStyle = color
      context.fillRect(0, 0, 1, 1)
      return context.getImageData(0, 0, 1, 1).data[3]
    }
    const style = getComputedStyle(element)

    return { fill: alpha(style.backgroundColor), border: alpha(style.borderTopColor) }
  })
}

test('the redesigned Electron message bubble fades to an outline as transparency increases (#164003)', async () => {
  const sandbox = createCoreSandbox('portal-bubble-transparency')
  const provider = await startScriptedProvider()
  const prompt = 'U1-bubble Check message bubble transparency'
  const reply = 'The transparency check is ready.'
  provider.script('U1-bubble', [{ text: [reply] }])
  writeProviderHome(sandbox.hermesHome, provider.url, 'security:\n  allow_lazy_installs: false\n')
  seedUiPreferences(sandbox.hermesHome, { 'hermes.desktop.agentShell.v1': 'true' })

  const devServer = process.env.HERMES_DESKTOP_DEV_SERVER
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox, devServer ? { HERMES_DESKTOP_DEV_SERVER: devServer } : {}))

  try {
    await waitForInteractive(app, page)
    await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal')

    await send(page, prompt)
    await expect(page.getByText(reply, { exact: true })).toBeVisible()
    const go = (hash: string) => page.evaluate(route => (location.hash = route), hash)
    const chat = await page.evaluate(() => location.hash)
    const bubble = page.locator('.composer-human-message').filter({ hasText: prompt })
    const slider = page.getByRole('slider', { name: 'Message bubble transparency', exact: true })
    const advanced = page.locator('summary').filter({ has: page.getByText('Advanced', { exact: true }) })

    const setTransparency = async (percent: number) => {
      await go('/settings?tab=config:appearance')
      await expect(advanced).toBeVisible()
      if (!(await slider.isVisible())) {
        await advanced.click()
      }
      await slider.press(percent === 100 ? 'End' : 'Home')
      for (let value = 0; percent === 50 && value < 50; value++) {
        await slider.press('ArrowRight')
      }
      await expect(slider).toHaveValue(String(percent))
      await go(chat)
      await page.mouse.move(0, 0)
      await expect(bubble).toBeVisible()

      return bubbleOpacity(bubble)
    }

    const full = await test.step('0% shows the default fill', () => setTransparency(0))
    expect(full.fill).toBeGreaterThan(0)
    expect(full.border).toBe(0)

    const half = await test.step('50% halves the fill opacity', () => setTransparency(50))
    expect(Math.abs(half.fill - full.fill / 2)).toBeLessThanOrEqual(1)
    expect(half.border).toBeGreaterThan(0)

    const clear = await test.step('100% shows only an outline', () => setTransparency(100))
    expect(clear.fill).toBe(0)
    expect(clear.border).toBeGreaterThan(half.border)
  } finally {
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})
