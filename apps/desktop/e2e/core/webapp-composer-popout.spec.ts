import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, send, webappLaunchLink, withWebapp } from './harness'

const PREFERENCES = {
  'hermes.desktop.composerPopout.gesturesEnabled': 'true',
  'hermes.desktop.guidance.v1': JSON.stringify({
    checkIn: 'dismissed',
    firstTimeSplash: 'seen',
    renameSplash: 'not_applicable',
    usageStatsOffer: 'cleared'
  })
}

const grabHandle = (page: Page) => page.locator('[data-slot="composer-drag-region"]:visible')
const floatingComposer = (page: Page) => page.locator('[data-slot="composer-root"][data-popped-out]:visible')

test('a floating composer re-grabs at its visible position after the window shrinks', async () => {
  await withWebapp('composer-popout', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, PREFERENCES)
    const wide = { height: 900, width: 1440 }
    const narrow = { height: 680, width: 936 }
    const page = await browser.newPage({ viewport: wide })
    // A covered handle fails here with what covers it, not at the test's own limit without a word.
    page.setDefaultTimeout(30_000)
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible()
    const handle = grabHandle(page)
    const floating = floatingComposer(page)
    const position = () =>
      floating.evaluate(el => {
        const { x, y } = el.getBoundingClientRect()

        return [Math.round(x), Math.round(y)]
      })

    // By the card's left margin: a new chat's project tab stands where the grab band above the card would be.
    await expect(page.locator('.portal-project-tab-trigger')).toBeVisible()
    await handle.dblclick({ position: { x: 2, y: 30 } })
    await expect(floating).toBeVisible()
    const box = (await floating.boundingBox())!
    await page.mouse.move(box.x + 2, box.y + 30)
    await page.mouse.down()
    await page.mouse.move(112, 115, { steps: 8 })
    await expect.poll(position).toEqual([110, 85])
    await page.mouse.up()

    await page.setViewportSize(narrow)
    await expect(floating).toBeInViewport({ ratio: 1 })
    await page.setViewportSize(wide)
    await expect.poll(position).toEqual([110, 85])
    await page.setViewportSize(narrow)
    await expect(floating).toBeInViewport({ ratio: 1 })
    const clamped = (await floating.boundingBox())!
    const grabX = clamped.x + clamped.width - 2
    const grabY = clamped.y + clamped.height / 2
    await page.mouse.move(grabX, grabY)
    await page.mouse.down()
    await expect(handle).toHaveAttribute('data-dragging', '')
    expect(await position()).toEqual([Math.round(clamped.x), Math.round(clamped.y)])
    await page.mouse.move(grabX + 100, grabY + 60, { steps: 6 })
    const moved = [Math.round(clamped.x) + 100, Math.round(clamped.y) + 60]
    await expect.poll(position).toEqual(moved)
    await page.mouse.up()
    expect(await position()).toEqual(moved)
  })
})

test('a chat with messages keeps the grab band above the docked composer', async () => {
  await withWebapp('composer-popout-band', async (sandbox, provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, PREFERENCES)
    provider.script('U1-popoutband', [{ text: ['POPOUT_BAND_REPLY'] }])
    const page = await browser.newPage({ viewport: { height: 900, width: 1440 } })
    page.setDefaultTimeout(30_000)
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible()
    await send(page, 'U1-popoutband')
    await expect(page.getByText('POPOUT_BAND_REPLY')).toBeVisible()
    await expect(page.locator('.portal-project-tab-trigger')).toHaveCount(0)

    // Hover waits until the composer has settled at the bottom and the band really takes the pointer.
    const band = { x: 60, y: 2 }
    await grabHandle(page).hover({ position: band })
    const docked = (await grabHandle(page).boundingBox())!
    await page.mouse.down()
    await page.mouse.move(docked.x + band.x, docked.y - 200, { steps: 8 })
    await expect(floatingComposer(page)).toBeVisible()
    await page.mouse.up()
    await expect(floatingComposer(page)).toBeVisible()

    await grabHandle(page).dblclick({ position: band })
    await expect(floatingComposer(page)).toHaveCount(0)
  })
})
