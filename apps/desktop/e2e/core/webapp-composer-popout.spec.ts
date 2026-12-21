import { expect, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

test('a floating composer re-grabs at its visible position after the window shrinks', async () => {
  await withWebapp('composer-popout', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.composerPopout.gesturesEnabled': 'true',
      'hermes.desktop.guidance.v1': JSON.stringify({
        checkIn: 'dismissed',
        firstTimeSplash: 'seen',
        renameSplash: 'not_applicable',
        usageStatsOffer: 'cleared'
      })
    })
    const wide = { height: 900, width: 1440 }
    const narrow = { height: 680, width: 936 }
    const page = await browser.newPage({ viewport: wide })
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible()
    const handle = page.locator('[data-slot="composer-drag-region"]:visible')
    const floating = page.locator('[data-slot="composer-root"][data-popped-out]:visible')
    const position = () =>
      floating.evaluate(el => {
        const { x, y } = el.getBoundingClientRect()

        return [Math.round(x), Math.round(y)]
      })

    await handle.dblclick({ position: { x: 60, y: 2 } })
    await expect(floating).toBeVisible()
    const box = (await floating.boundingBox())!
    await page.mouse.move(box.x + 60, box.y + 2)
    await page.mouse.down()
    await page.mouse.move(170, 87, { steps: 8 })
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
