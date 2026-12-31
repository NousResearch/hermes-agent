/** An opened Library photo is seen whole, on the page and full screen (#174593). Only a real layout shows it. */

import { writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { expect, type Locator, test } from '@playwright/test'

import { composer, send, webappLaunchLink, withWebapp } from './harness'

const PHOTOS = [
  ['tall.svg', 900, 2200],
  ['wide.svg', 2400, 900],
  ['small.svg', 120, 90],
  ['large.svg', 6000, 8000]
] as const

/** Loaded, in its own proportions, and inside the window and every box that clips or scrolls it. */
const shownWhole = (photo: Locator) =>
  photo.evaluate((node: HTMLImageElement) => {
    const box = node.getBoundingClientRect()
    const inside = (area: { bottom: number; left: number; right: number; top: number }) =>
      box.left >= area.left - 1 &&
      box.top >= area.top - 1 &&
      box.right <= area.right + 1 &&
      box.bottom <= area.bottom + 1

    let whole =
      box.width > 0 &&
      Math.abs((box.width / box.height) * (node.naturalHeight / node.naturalWidth) - 1) < 0.05 &&
      inside({ bottom: innerHeight, left: 0, right: innerWidth, top: 0 })

    for (let parent = node.parentElement; parent; parent = parent.parentElement) {
      if (getComputedStyle(parent).overflow !== 'visible') {
        whole &&= inside(parent.getBoundingClientRect())
      }
    }

    return whole
  })

test('an opened Library photo is shown whole on the page and full screen', async () => {
  await withWebapp('webapp-library-photo-fit', async (sandbox, provider, browser) => {
    const media = PHOTOS.map(([name, width, height]) => {
      const file = join(sandbox.root, name)
      writeFileSync(
        file,
        `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><rect width="100%" height="100%" fill="#1d4ed8"/></svg>`
      )

      return `MEDIA:${file}`
    })

    provider.script('U1-photofit', [{ text: [`${media.join('\n')}\n\nPHOTOS_READY`] }])

    const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height: 900, width: 1440 } })
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await send(page, 'U1-photofit')
    await expect(page.getByText('PHOTOS_READY')).toBeVisible({ timeout: 30_000 })
    await page.evaluate(() => {
      window.location.hash = '#/artifacts?tab=image'
    })

    for (const viewport of [
      { height: 900, width: 1440 },
      { height: 700, width: 900 }
    ]) {
      await page.setViewportSize(viewport)

      for (const [name] of PHOTOS) {
        const label = `${name} at ${viewport.width}x${viewport.height}`
        await page.locator('.library-card', { hasText: name }).click()
        await expect.poll(() => shownWhole(page.locator('.library-preview-image img')), label).toBe(true)
        await page.locator('.library-preview-image').click()
        await expect.poll(() => shownWhole(page.locator('.library-lightbox-body > img')), `${label}, full`).toBe(true)
        await page.keyboard.press('Escape')
        await expect(page.locator('.library-lightbox')).toHaveCount(0)
        await page.locator('.library-back').click()
      }
    }
  })
})
