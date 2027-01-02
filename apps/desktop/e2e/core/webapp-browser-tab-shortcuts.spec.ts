import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import {
  composer,
  currentSessionId,
  recordWebSockets,
  send,
  webappLaunchLink,
  withWebapp,
  writeProviderHome
} from './harness'

test('Ctrl+1..9 in a Webapp browser tab never cancels browser tab switching or opens a new session', async () => {
  await withWebapp('browser-tab-shortcuts', async (sandbox, provider, browser) => {
    const analystHome = path.join(sandbox.hermesHome, 'profiles', 'analyst')
    writeProviderHome(analystHome, provider.url)

    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })

    try {
      const page = await context.newPage()
      const ws = recordWebSockets(page)
      const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()

      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      provider.script('U1-tabkeys', [{ text: ['A1-tabkeys stay in this session.'] }])
      await send(page, 'U1-tabkeys keep this session open', 'Enter', ws)
      await expect(viewport).toContainText('A1-tabkeys stay in this session.', { timeout: 60_000 })

      const sessionId = await currentSessionId(page)
      expect(sessionId).toBeTruthy()

      await page.evaluate(() => {
        const log: Array<{ code: string; defaultPrevented: boolean }> = []
        ;(window as unknown as { __ctrlDigitLog?: typeof log }).__ctrlDigitLog = log
        window.addEventListener('keydown', event => {
          if (event.ctrlKey && !event.altKey && !event.metaKey && /^Digit[1-9]$/.test(event.code)) {
            log.push({ code: event.code, defaultPrevented: event.defaultPrevented })
          }
        })
      })

      await composer(page).click()
      for (let slot = 1; slot <= 9; slot += 1) {
        await page.keyboard.press(`Control+Digit${slot}`)
      }

      await page.mouse.click(640, 200)
      await page.keyboard.press('Control+Digit1')

      const recorded = await page.evaluate(
        () =>
          (window as unknown as { __ctrlDigitLog?: Array<{ code: string; defaultPrevented: boolean }> })
            .__ctrlDigitLog ?? []
      )

      expect(recorded).toHaveLength(10)
      expect(recorded.filter(entry => entry.defaultPrevented)).toEqual([])
      expect(await currentSessionId(page)).toBe(sessionId)
      await expect(viewport).toContainText('A1-tabkeys stay in this session.')
      expect(page.url()).not.toContain('profile=analyst')
    } finally {
      await context.close()
    }
  })
})
