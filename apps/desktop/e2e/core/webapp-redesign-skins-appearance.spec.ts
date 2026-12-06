/**
 * HADESK-253 / #162912: Real-Chromium regression coverage for Portal custom-skin
 * split-pane backdrop uniformity, side tool pane surface painting, Portal composer
 * text-size scaling, and hiding the dead Tab Strip row in Portal Settings.
 */

import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, send, webappLaunchLink, withWebapp } from './harness'

async function meanRgbOfClip(page: Page, clip: { x: number; y: number; width: number; height: number }) {
  const png = await page.screenshot({ animations: 'disabled', clip })
  const base64 = png.toString('base64')

  return page.evaluate(async encoded => {
    const raw = atob(encoded)
    const bytes = new Uint8Array(raw.length)

    for (let index = 0; index < raw.length; index += 1) {
      bytes[index] = raw.charCodeAt(index)
    }

    const bitmap = await createImageBitmap(new Blob([bytes], { type: 'image/png' }))
    const canvas = window.document.createElement('canvas')
    canvas.width = bitmap.width
    canvas.height = bitmap.height
    const context = canvas.getContext('2d')!
    context.drawImage(bitmap, 0, 0)
    const { data } = context.getImageData(0, 0, canvas.width, canvas.height)
    bitmap.close()

    let red = 0
    let green = 0
    let blue = 0
    const count = data.length / 4

    for (let offset = 0; offset < data.length; offset += 4) {
      red += data[offset]!
      green += data[offset + 1]!
      blue += data[offset + 2]!
    }

    return [red / count, green / count, blue / count] as const
  }, base64)
}

async function readSplitPaneAudit(page: Page) {
  return page.evaluate(() => {
    const rootStyle = getComputedStyle(window.document.documentElement)
    const groups = [...window.document.querySelectorAll<HTMLElement>('[data-tree-group][data-zone-pane]:not([data-pane-host])')]
    const chatGroups = groups
      .filter(group => Boolean(group.querySelector('[data-chat-surface]')))
      .sort((a, b) => a.getBoundingClientRect().top - b.getBoundingClientRect().top)

    const describeGroup = (group: HTMLElement) => {
      const surface = group.querySelector<HTMLElement>('[data-chat-surface]')!
      const bounds = group.querySelector<HTMLElement>('[data-slot="composer-bounds"]')!
      const strip = group.querySelector<HTMLElement>('[data-zone-tabstrip]')!
      const surfaceRect = surface.getBoundingClientRect()
      const stripRect = strip.getBoundingClientRect()

      return {
        boundsBg: getComputedStyle(bounds).backgroundColor,
        groupBgImage: getComputedStyle(group).backgroundImage,
        hasWindowTop: group.hasAttribute('data-window-top'),
        landing: surface.getAttribute('data-chat-landing'),
        stripBg: getComputedStyle(strip).backgroundColor,
        stripClip: {
          height: Math.max(4, Math.floor(stripRect.height - 16)),
          width: 48,
          x: Math.floor(stripRect.right - 120),
          y: Math.floor(stripRect.top + 8)
        },
        surfaceBg: getComputedStyle(surface).backgroundColor,
        surfaceClip: {
          height: 32,
          width: 32,
          x: Math.floor(surfaceRect.left + 12),
          y: Math.floor(surfaceRect.top + 24)
        },
        unfocused: surface.hasAttribute('data-chat-unfocused')
      }
    }

    return {
      customSkin: window.document.documentElement.hasAttribute('data-custom-skin'),
      dark: window.document.documentElement.classList.contains('dark'),
      panelNoise: rootStyle.getPropertyValue('--artwork-panel-noise').trim(),
      panes: chatGroups.map(describeGroup),
      portal: window.document.documentElement.dataset.shell === 'portal',
      stageNoise: rootStyle.getPropertyValue('--artwork-stage-noise').trim()
    }
  })
}

async function readPortalComposerMetrics(page: Page) {
  return page.evaluate(() => {
    const emptyComposers = [...window.document.querySelectorAll<HTMLElement>('[data-portal-composer]')].filter(root =>
      Boolean(root.querySelector('[data-slot="composer-rich-input"][data-empty]'))
    )
    const target = emptyComposers[0] ?? window.document.querySelector<HTMLElement>('[data-portal-composer]')
    const input = target?.querySelector<HTMLElement>('[data-slot="composer-rich-input"]')
    const placeholder = target?.querySelector<HTMLElement>('.portal-composer-placeholder')

    if (!input || !placeholder) {
      return null
    }

    const inputStyle = getComputedStyle(input)
    const placeholderStyle = getComputedStyle(placeholder)

    return {
      inputFontSize: Number.parseFloat(inputStyle.fontSize),
      inputLineHeight: Number.parseFloat(inputStyle.lineHeight),
      placeholderFontSize: Number.parseFloat(placeholderStyle.fontSize),
      placeholderHeight: Number.parseFloat(placeholderStyle.height)
    }
  })
}

async function openVerticalSplitBelow(page: Page) {
  const newChatButton = page.locator('[data-slot="new-session-split"] button').first()
  await expect(newChatButton).toBeVisible({ timeout: 30_000 })
  await newChatButton.click({ button: 'right' })

  const splitTrigger = page.getByRole('menuitem', { name: 'Open in split' })
  await expect(splitTrigger).toBeVisible({ timeout: 10_000 })
  await splitTrigger.hover()

  const downItem = page.getByRole('menuitem', { name: 'Down', exact: true })
  await expect(downItem).toBeVisible({ timeout: 10_000 })
  await downItem.click()

  await expect(page.locator('[data-tree-group][data-zone-pane]:not([data-pane-host]) [data-chat-surface]')).toHaveCount(2, {
    timeout: 30_000
  })
}

async function openFilesSidePanel(page: Page) {
  const sideToggle = page.locator('[data-slot="portal-side-panel-toggle"]').first()
  await expect(sideToggle).toBeVisible({ timeout: 15_000 })
  const addTool = page.locator('[data-slot="portal-panel-add-tool"]')

  if (!(await addTool.isVisible())) {
    await sideToggle.click()
  }

  await expect(addTool).toBeVisible({ timeout: 15_000 })
  await addTool.click()

  const filesItem = page.getByRole('menuitem', { name: 'Files', exact: true })
  await expect(filesItem).toBeVisible({ timeout: 10_000 })
  await filesItem.click()

  const filesZone = page.locator('[data-tree-group]:not([data-pane-host])[data-zone-pane="files"]')
  await expect(filesZone).toBeVisible({ timeout: 15_000 })

  return filesZone
}

test('Portal custom skin keeps split-pane backdrops uniform, scales composer text, and hides dead Tab Strip setting', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-redesign-skins', async (sandbox, provider, browser) => {
    provider.script('U1-split', [{ text: ['Top conversation ready.'] }])

    seedUiPreferences(
      sandbox.hermesHome,
      {
        ...DISCOVERY_SPLASHES_SEEN,
        'hermes-desktop-mode-v1': 'light',
        'hermes-desktop-theme-v2': 'noir',
        'hermes.desktop.chat-text-scale.v1': '110',
        'hermes.desktop.interfaceMode.v1': 'advanced'
      },
      { overwrite: true }
    )

    const context = await browser.newContext({
      colorScheme: 'light',
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 900 }
    })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()

    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    // Move the top pane out of landing into a live conversation so both split panes share the conversation veil.
    await send(page, 'U1-split')
    await expect(page.locator('[data-chat-surface]').first()).toHaveAttribute('data-chat-landing', 'false', {
      timeout: 30_000
    })

    // 1. Custom skin drops Portal grain PNGs and paints vertical split panes uniformly.
    await openVerticalSplitBelow(page)

    // Focus the bottom pane so the top pane is unfocused (exact split-pane scenario from #162912).
    const bottomInput = page.locator(
      '[data-tree-group][data-zone-pane]:not([data-pane-host]):not([data-window-top]) [data-slot="composer-rich-input"]'
    )
    await expect(bottomInput).toBeVisible({ timeout: 15_000 })
    await bottomInput.click()
    await expect(page.locator('[data-tree-group][data-zone-pane][data-window-top] [data-chat-surface]')).toHaveAttribute(
      'data-chat-unfocused',
      ''
    )

    const audit = await readSplitPaneAudit(page)

    expect(audit.portal).toBe(true)
    expect(audit.customSkin).toBe(true)
    expect(audit.dark).toBe(false)
    expect(audit.panelNoise).not.toContain('portal-noise')
    expect(audit.stageNoise).not.toContain('portal-noise')
    expect(audit.panes).toHaveLength(2)

    const [topPane, bottomPane] = audit.panes as [
      (typeof audit.panes)[number],
      (typeof audit.panes)[number]
    ]

    expect(topPane.hasWindowTop).toBe(true)
    expect(bottomPane.hasWindowTop).toBe(false)
    expect(topPane.surfaceBg).toBe('rgba(0, 0, 0, 0)')
    expect(bottomPane.surfaceBg).toBe('rgba(0, 0, 0, 0)')
    expect(topPane.boundsBg).toBe('rgba(0, 0, 0, 0)')
    expect(bottomPane.boundsBg).toBe('rgba(0, 0, 0, 0)')
    expect(topPane.stripBg).toBe('rgba(0, 0, 0, 0)')
    expect(bottomPane.stripBg).toBe('rgba(0, 0, 0, 0)')
    expect(bottomPane.groupBgImage).toBe(topPane.groupBgImage)

    const topSurfaceRgb = await meanRgbOfClip(page, topPane.surfaceClip)
    const bottomSurfaceRgb = await meanRgbOfClip(page, bottomPane.surfaceClip)
    const topStripRgb = await meanRgbOfClip(page, topPane.stripClip)
    const bottomStripRgb = await meanRgbOfClip(page, bottomPane.stripClip)

    for (let channel = 0; channel < 3; channel += 1) {
      expect(Math.abs(topSurfaceRgb[channel]! - bottomSurfaceRgb[channel]!)).toBeLessThan(1.5)
      expect(Math.abs(topStripRgb[channel]! - bottomStripRgb[channel]!)).toBeLessThan(1.5)
      expect(topSurfaceRgb[channel]!).toBeGreaterThan(247)
    }

    // 2. Side tool panes (Files) paint the sidebar surface instead of being clobbered by stage veil.
    const filesZone = await openFilesSidePanel(page)
    const filesBgImage = await filesZone.evaluate(element => getComputedStyle(element).backgroundImage)

    expect(filesBgImage).not.toBe(topPane.groupBgImage)
    expect(filesBgImage).not.toContain('portal-noise')

    // 3. Portal composer editor and placeholder scale with Chat Text Size (Default 110% -> Large 125%).
    const defaultMetrics = await readPortalComposerMetrics(page)

    expect(defaultMetrics).not.toBeNull()
    expect(defaultMetrics!.inputFontSize).toBeCloseTo(15, 1)
    expect(defaultMetrics!.inputLineHeight).toBeCloseTo(22, 1)
    expect(defaultMetrics!.placeholderFontSize).toBeCloseTo(15, 1)
    expect(defaultMetrics!.placeholderHeight).toBeCloseTo(22, 1)

    await page.evaluate(() => {
      window.location.hash = '#/settings?tab=config:appearance'
    })

    const scaleRow = page.locator('#setting-field-appearance\\.chat-text-scale')
    await expect(scaleRow).toBeVisible({ timeout: 30_000 })
    await scaleRow.getByRole('button', { name: 'Large', exact: true }).click()

    await expect
      .poll(() =>
        page.evaluate(() => getComputedStyle(window.document.documentElement).getPropertyValue('--chat-text-scale').trim())
      )
      .toBe('1.25')

    // 4. Dead Tab Strip setting is hidden in Portal Advanced settings and retained in Classic.
    const advancedDetails = page.locator('details').first()
    await expect(advancedDetails).toBeVisible({ timeout: 15_000 })
    await advancedDetails.locator('summary').click()
    await expect(page.locator('#setting-field-appearance\\.backdrop')).toBeVisible({ timeout: 15_000 })
    await expect(page.locator('#setting-field-appearance\\.tab-strip')).toHaveCount(0)

    await page.evaluate(() => {
      window.location.hash = '#/'
    })
    await expect(composer(page)).toBeVisible({ timeout: 30_000 })

    const largeMetrics = await readPortalComposerMetrics(page)

    expect(largeMetrics).not.toBeNull()
    expect(largeMetrics!.inputFontSize).toBeCloseTo((15 * 125) / 110, 1)
    expect(largeMetrics!.inputLineHeight).toBeCloseTo((22 * 125) / 110, 1)
    expect(largeMetrics!.placeholderFontSize).toBeCloseTo((15 * 125) / 110, 1)
    expect(largeMetrics!.placeholderHeight).toBeCloseTo((22 * 125) / 110, 1)

    // Touch Webapp keeps the 16px zoom floor at Default (110%) and scales the editor to ~17px at Large (125%).
    const touchContext = await browser.newContext({
      colorScheme: 'light',
      hasTouch: true,
      isMobile: true,
      reducedMotion: 'reduce',
      viewport: { width: 820, height: 900 }
    })

    try {
      await touchContext.addInitScript(() => {
        localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
      })
      const touchPage = await touchContext.newPage()
      await touchPage.goto(webappLaunchLink(sandbox))
      await expect(composer(touchPage)).toBeVisible({ timeout: 60_000 })

      const touchMedia = await touchPage.evaluate(() => window.matchMedia('(hover: none), (pointer: coarse)').matches)
      expect(touchMedia).toBe(true)

      // Hydrated preference is currently Large (125%): touch editor must scale above the 16px floor.
      await expect
        .poll(() =>
          touchPage.evaluate(() =>
            getComputedStyle(window.document.documentElement).getPropertyValue('--chat-text-scale').trim()
          )
        )
        .toBe('1.25')
      const touchLarge = await readPortalComposerMetrics(touchPage)
      expect(touchLarge).not.toBeNull()
      expect(touchLarge!.inputFontSize).toBeCloseTo((15 * 125) / 110, 1)
      expect(touchLarge!.placeholderFontSize).toBeCloseTo((15 * 125) / 110, 1)

      // Switching back to Default (110%) via Settings keeps the 16px iOS-zoom floor on touch.
      await touchPage.evaluate(() => {
        window.location.hash = '#/settings?tab=config:appearance'
      })
      const touchScaleRow = touchPage.locator('#setting-field-appearance\\.chat-text-scale')
      await expect(touchScaleRow).toBeVisible({ timeout: 30_000 })
      await touchScaleRow.getByRole('button', { name: 'Default', exact: true }).click()
      await expect
        .poll(() =>
          touchPage.evaluate(() =>
            getComputedStyle(window.document.documentElement).getPropertyValue('--chat-text-scale').trim()
          )
        )
        .toBe('1.1')
      await touchPage.evaluate(() => {
        window.location.hash = '#/'
      })
      await expect(composer(touchPage)).toBeVisible({ timeout: 30_000 })

      const touchDefault = await readPortalComposerMetrics(touchPage)
      expect(touchDefault).not.toBeNull()
      expect(touchDefault!.inputFontSize).toBeCloseTo(16, 1)
    } finally {
      await touchContext.close()
    }

    // At the supported 90% text size (18px line-height < 36px min-height), an empty or single-line
    // Portal composer must stay collapsed with zero ResizeObserver expand/collapse oscillation.
    await page.evaluate(() => {
      const root = window.document.documentElement
      root.style.setProperty('--chat-text-scale', '0.9')
      root.style.setProperty('--chat-text-scale-relative', String(90 / 110))
    })

    const stabilityAt90 = await page.evaluate(async () => {
      const body = window.document.querySelector<HTMLElement>('[data-slot="portal-composer-body"]')!
      const input = window.document.querySelector<HTMLElement>('[data-portal-composer] [data-slot="composer-rich-input"]')!
      let flips = 0
      const observer = new MutationObserver(() => {
        flips += 1
      })
      observer.observe(body, { attributeFilter: ['data-expanded'], attributes: true })
      await new Promise(resolve => setTimeout(resolve, 250))
      observer.disconnect()

      return {
        expanded: body.hasAttribute('data-expanded'),
        flips,
        lineHeight: Number.parseFloat(getComputedStyle(input).lineHeight)
      }
    })

    expect(stabilityAt90.lineHeight).toBeCloseTo(18, 1)
    expect(stabilityAt90.expanded).toBe(false)
    expect(stabilityAt90.flips).toBe(0)

    // Typing a short single-line draft at 90% must also record zero data-expanded flips across typing and settle.
    await page.evaluate(() => {
      const body = window.document.querySelector<HTMLElement>('[data-slot="portal-composer-body"]')!
      const state = { flips: 0 }
      const observer = new MutationObserver(() => {
        state.flips += 1
      })
      observer.observe(body, { attributeFilter: ['data-expanded'], attributes: true })
      ;(window as unknown as { __composer90Watch?: { observer: MutationObserver; state: { flips: number } } }).__composer90Watch = {
        observer,
        state
      }
    })

    const firstInput = page.locator('[data-portal-composer] [data-slot="composer-rich-input"]').first()
    await firstInput.click()
    await page.keyboard.type('hi')

    const typedAt90 = await page.evaluate(async () => {
      await new Promise(resolve => setTimeout(resolve, 250))
      const handle = (window as unknown as { __composer90Watch?: { observer: MutationObserver; state: { flips: number } } }).__composer90Watch
      handle?.observer.disconnect()
      delete (window as unknown as { __composer90Watch?: unknown }).__composer90Watch
      const body = window.document.querySelector<HTMLElement>('[data-slot="portal-composer-body"]')!

      return {
        expanded: body.hasAttribute('data-expanded'),
        flips: handle?.state.flips ?? -1
      }
    })

    expect(typedAt90.expanded).toBe(false)
    expect(typedAt90.flips).toBe(0)

    const classicUrl = new URL(page.url())
    classicUrl.searchParams.set('shell', 'classic')
    classicUrl.hash = '#/settings?tab=config:appearance&page=window-layout'
    await page.goto(classicUrl.toString())
    await expect(page.locator('#setting-field-appearance\\.tab-strip')).toBeVisible({ timeout: 30_000 })

    await context.close()
  })
})
