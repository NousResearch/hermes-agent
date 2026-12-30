import { join } from 'node:path'

import { expect, test } from '@playwright/test'

import { DESKTOP_ROOT, launchCoreChromium } from './harness'

test('Portal theme durations change transitions but not activity keyframes or reduced motion', async () => {
  const browser = await launchCoreChromium()
  try {
    const page = await browser.newPage({ reducedMotion: 'no-preference' })
    await page.setContent(`
      <html data-shell="portal"><body>
        <div data-slot="thread-timeline"></div>
        <div data-slot="aui_turn-activity"><span class="aui-wait-label">Working</span></div>
        <div data-slot="portal-status-bar"></div>
      </body></html>
    `)
    for (const file of [
      'app/redesign/tokens/motion.css',
      'app/redesign/portal-status-bar.css',
      'components/assistant-ui/thread/redesign.css'
    ]) {
      await page.addStyleTag({ path: join(DESKTOP_ROOT, 'src', file) })
    }

    const durations = () =>
      page.evaluate(() => ({
        timeline: getComputedStyle(document.querySelector('[data-slot="thread-timeline"]')!).transitionDuration,
        activity: getComputedStyle(document.querySelector('.aui-wait-label')!).animationDuration,
        status: getComputedStyle(document.querySelector('[data-slot="portal-status-bar"]')!).transitionDuration
      }))

    expect(await durations()).toEqual({ timeline: '0.18s', activity: '0.18s', status: '0.24s' })
    await page.evaluate(() => {
      document.documentElement.style.setProperty('--theme-portal-base', '470ms')
      document.documentElement.style.setProperty('--theme-portal-slow', '490ms')
    })
    expect(await durations()).toEqual({ timeline: '0.47s', activity: '0.18s', status: '0.49s' })

    await page.emulateMedia({ reducedMotion: 'reduce' })
    expect(await durations()).toEqual({ timeline: '0s', activity: '0s', status: '0s' })
  } finally {
    await browser.close()
  }
})
