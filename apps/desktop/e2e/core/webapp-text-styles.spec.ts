import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

/** Draw one element on top of the app and screenshot its line. */
async function drawn(page: Page, html: string): Promise<Buffer> {
  await page.evaluate(async markup => {
    document.getElementById('probe')?.remove()
    const probe = document.createElement('div')
    probe.id = 'probe'
    probe.style.cssText =
      'position:fixed;inset:0 auto auto 0;width:400px;height:40px;z-index:99999;background:#fff;color:#000;font:20px var(--portal-font-body)'
    probe.innerHTML = markup
    document.body.append(probe)
    await document.fonts.ready
  }, html)

  return page.locator('#probe').screenshot()
}

test('label weight and text selection in the built Webapp', async () => {
  await withWebapp('webapp-text-styles', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, DISCOVERY_SPLASHES_SEEN)
    const page = await browser.newPage({ viewport: { height: 900, width: 1440 } })
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal')

    const language = (lang: string) => page.evaluate(value => void (document.documentElement.lang = value), lang)
    const label = '<span class="font-medium">Agents</span>'
    const at600 = '<span style="font-weight:600">Agents</span>'

    // The bundled faces draw a label at 600 in every language.
    for (const lang of ['en', 'ja']) {
      await language(lang)
      expect((await drawn(page, label)).equals(await drawn(page, at600)), lang).toBe(true)
    }

    // A chosen font with no bold of its own keeps the bold the browser makes for it.
    await language('en')
    await page.evaluate(() => {
      const style = document.createElement('style')
      style.textContent =
        "@font-face { font-family: 'Regular Only'; font-weight: 400; src: local('DejaVu Sans'), local('Liberation Sans'), local('Arial'); }"
      document.head.append(style)
      document.documentElement.style.setProperty('--dt-font-chosen', "'Regular Only'")
    })
    const chosen = await drawn(page, label)
    expect(chosen.equals(await drawn(page, at600))).toBe(true)
    expect(chosen.equals(await drawn(page, '<span style="font-weight:500">Agents</span>'))).toBe(false)

    // A page's name and an id can be selected; the same text inside a control cannot.
    await drawn(
      page,
      '<h1>name</h1><code>id</code><button><code>id</code></button><div role="tab"><code>id</code></div>'
    )
    const selectable = await page
      .locator('#probe :is(h1, code)')
      .evaluateAll(nodes => nodes.map(node => getComputedStyle(node).userSelect))
    expect(selectable).toEqual(['text', 'text', 'none', 'none'])
  })
})
