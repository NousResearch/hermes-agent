import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { webappLaunchLink, withWebapp } from './harness'

const CARD_FLOOR = 322

async function measure(page: Page, height: number) {
  await page.setViewportSize({ height, width: 1440 })

  return page.evaluate(async () => {
    await new Promise(resolve => {
      requestAnimationFrame(() => requestAnimationFrame(resolve))
    })

    const scroller = document.querySelector('.agent-page-scroll')!
    const card = document.querySelector('.agent-settings-instructions')!
    const footer = document.querySelector('.agent-settings-instructions-footer')!
    const text = card.querySelector('.cm-scroller')!

    return {
      card: Math.round(card.getBoundingClientRect().height),
      footerInView: footer.getBoundingClientRect().bottom <= scroller.getBoundingClientRect().bottom + 1,
      pageScrolls: scroller.scrollHeight > scroller.clientHeight + 1,
      textScrolls: text.scrollHeight > text.clientHeight + 1
    }
  })
}

test('the agent Instructions editor grows with the window and keeps Save in view (#163275)', async () => {
  await withWebapp('agent-instructions-height', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, DISCOVERY_SPLASHES_SEEN)
    const page = await browser.newPage({ viewport: { height: 900, width: 1440 } })
    await page.goto(webappLaunchLink(sandbox))
    await expect(page.getByRole('navigation', { name: 'Hermes', exact: true })).toBeVisible({ timeout: 120_000 })
    await page.evaluate(() => {
      window.location.hash = '#/settings?agentProfile=default&panel=settings&tab=agent:instructions'
    })

    const editor = page.locator('.agent-settings-instructions .cm-content')
    await expect(editor).toBeVisible({ timeout: 20_000 })
    await editor.fill(Array.from({ length: 160 }, (_, i) => `${i + 1}. Speak plainly.`).join('\n'))

    const normal = await measure(page, 900)
    const tall = await measure(page, 1200)

    expect(normal.card).toBeGreaterThan(CARD_FLOOR)
    // Every pixel the window gains goes to the editor.
    expect(tall.card - normal.card).toBe(300)

    for (const size of [normal, tall]) {
      expect(size).toMatchObject({ footerInView: true, pageScrolls: false, textScrolls: true })
    }

    expect((await measure(page, 420)).card).toBe(CARD_FLOOR)
  })
})
