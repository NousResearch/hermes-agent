import { appendFileSync } from 'node:fs'

import { chromium, expect, type Page, test } from '@playwright/test'

import {
  composer,
  coreAppEnv,
  createCoreSandbox,
  freePort,
  launchCoreApp,
  waitForInteractive,
  webappLaunchLink,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

async function openAppearance(page: Page) {
  await page.evaluate(() => {
    location.hash = '/settings?tab=config:appearance'
  })
}

async function captureAppearance(page: Page, path: string) {
  const remoteDisplayNotice = page.getByRole('status').filter({ hasText: 'Software rendering active' })

  if (await remoteDisplayNotice.isVisible()) {
    await remoteDisplayNotice.getByRole('button').click()
    await expect(remoteDisplayNotice).toBeHidden()
  }

  await page.screenshot({ animations: 'disabled', path })
}

async function selectKorean(page: Page, before: string) {
  await openAppearance(page)
  const englishSwitcher = page.getByRole('button', { name: 'Switch language', exact: true })
  await englishSwitcher.click({ trial: true })
  await captureAppearance(page, before)
  await englishSwitcher.click()
  await page.getByRole('combobox').fill('Korean')
  await expect(page.getByRole('option', { name: /한국어/ })).toHaveCount(1)
  await page.getByRole('combobox').press('Enter')
  await expect(page.locator('html')).toHaveAttribute('lang', 'ko')
  const switcher = page.getByRole('button', { name: '언어 전환' })
  await expect(switcher).toContainText('한국어')
  await expect(switcher).toBeEnabled()
  await expect(switcher).toHaveAttribute('aria-expanded', 'false')
}

test('Desktop offers bundled Korean on a fresh profile and remembers it on restart', async () => {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('bundled-ko-desktop')
  writeProviderHome(sandbox.hermesHome, provider.url)
  let live: Awaited<ReturnType<typeof launchCoreApp>> | undefined

  try {
    live = await launchCoreApp(coreAppEnv(sandbox))
    await waitForInteractive(live.app, live.page, 90_000)
    await selectKorean(live.page, test.info().outputPath('desktop-english.png'))
    await live.app.close()
    live = await launchCoreApp(coreAppEnv(sandbox))
    await waitForInteractive(live.app, live.page, 60_000)
    await expect(live.page.locator('html')).toHaveAttribute('lang', 'ko')
    await openAppearance(live.page)
    const switcher = live.page.getByRole('button', { name: '언어 전환' })
    await expect(switcher).toContainText('한국어')
    await switcher.click({ trial: true })
    await captureAppearance(live.page, test.info().outputPath('desktop-korean.png'))
  } finally {
    await live?.app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})

test('touch Webapp offers bundled Korean on a fresh profile and remembers it on reload', async () => {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('bundled-ko-webapp')
  writeProviderHome(sandbox.hermesHome, provider.url)
  appendFileSync(sandbox.hermesHome + '/config.yaml', `\nwebapp:\n  enabled: true\n  port: ${await freePort()}\n`)
  const browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM })

  try {
    const context = await browser.newContext({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true })
    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })
    const page = await context.newPage()
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible()
    await selectKorean(page, test.info().outputPath('touch-webapp-english.png'))
    await page.reload()
    await expect(page.locator('html')).toHaveAttribute('lang', 'ko')
    const switcher = page.getByRole('button', { name: '언어 전환' })
    await expect(switcher).toContainText('한국어')
    await switcher.click({ trial: true })
    await captureAppearance(page, test.info().outputPath('touch-webapp-korean.png'))
  } finally {
    await browser.close()
    await provider.close()
    sandbox.cleanup()
  }
})
