/**
 * HADESK-429 / #164523: Real-Chromium regression coverage proving the Portal
 * composer status stack (`[data-slot="composer-status-stack"] > div`) paints
 * the same solid `--portal-composer-fill` surface and hairline frame as the
 * composer card across Portal Dark, Portal Light, Custom Skins, scrolled/hover/
 * focus/expanded/compact/streaming states, drops idle transform/backdrop-filter
 * layers, and leaves Classic untouched.
 */

import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, send, webappLaunchLink, withWebapp } from './harness'
import { gate } from './provider'

interface StatusCardAudit {
  backingBackdrop: string
  backingBg: string
  backingClip: { height: number; width: number; x: number; y: number }
  cardBackdrop: string
  cardBg: string
  cardBorderBottom: string
  cardBorderTop: string
  cardClip: { height: number; width: number; x: number; y: number }
  cardFillVar: string
  cardTransition: string
  drawerTransform: string
  rootFillVar: string
  surfaceBorderTop: string
}

async function meanRgbOfClip(page: Page, clip: { height: number; width: number; x: number; y: number }) {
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

async function readStatusCardAudit(page: Page): Promise<StatusCardAudit | null> {
  return page.evaluate(() => {
    const stack = window.document.querySelector<HTMLElement>('[data-slot="composer-status-stack"]')
    const card = stack?.querySelector<HTMLElement>(':scope > div')
    const root = window.document.querySelector<HTMLElement>('[data-slot="composer-root"]')
    const surface = window.document.querySelector<HTMLElement>('[data-slot="composer-surface"]')
    const backing = surface?.querySelector<HTMLElement>(':scope > div[aria-hidden]')
    const drawerContent = window.document.querySelector<HTMLElement>('.status-drawer-content')

    if (!card || !root || !surface || !backing || !drawerContent) {
      return null
    }

    const cardStyle = getComputedStyle(card)
    const surfaceStyle = getComputedStyle(surface)
    const backingStyle = getComputedStyle(backing)
    const rootStyle = getComputedStyle(root)
    const drawerStyle = getComputedStyle(drawerContent)
    const cardRect = card.getBoundingClientRect()
    const backingRect = backing.getBoundingClientRect()

    // Sample between the short status label and the goal controls on the right,
    // and an uncluttered strip near the bottom center of the composer surface backing.
    return {
      backingBackdrop: backingStyle.backdropFilter,
      backingBg: backingStyle.backgroundColor,
      backingClip: {
        height: 8,
        width: 24,
        x: Math.floor(backingRect.left + backingRect.width * 0.45),
        y: Math.floor(backingRect.bottom - 14)
      },
      cardBackdrop: cardStyle.backdropFilter,
      cardBg: cardStyle.backgroundColor,
      cardBorderBottom: cardStyle.borderBottomColor,
      cardBorderTop: cardStyle.borderTopColor,
      cardClip: {
        height: 8,
        width: 24,
        x: Math.floor(cardRect.left + cardRect.width / 2) - 12,
        y: Math.floor(cardRect.top + Math.max(4, (cardRect.height - 8) / 2))
      },
      cardFillVar: cardStyle.getPropertyValue('--composer-fill').trim(),
      cardTransition: cardStyle.transitionProperty,
      drawerTransform: drawerStyle.transform,
      rootFillVar: rootStyle.getPropertyValue('--composer-fill').trim(),
      surfaceBorderTop: surfaceStyle.borderTopColor
    }
  })
}

async function assertPortalStatusCardMatchesComposer(page: Page, label: string) {
  let latest: StatusCardAudit | null = null

  await expect
    .poll(
      async () => {
        latest = await readStatusCardAudit(page)

        return latest !== null
      },
      { message: `${label}: status card and composer backing mounted` }
    )
    .toBe(true)

  const audit = latest!
  expect(audit.cardFillVar, `${label}: --composer-fill matches composer-root`).toBe(audit.rootFillVar)
  expect(audit.cardBg, `${label}: backgroundColor matches composer backing`).toBe(audit.backingBg)
  expect(audit.cardBg, `${label}: backgroundColor is opaque, not transparent`).not.toBe('rgba(0, 0, 0, 0)')
  expect(audit.cardBorderTop, `${label}: top border matches composer surface frame`).toBe(audit.surfaceBorderTop)
  expect(audit.cardBorderTop, `${label}: visible hairline top border`).not.toBe('rgba(0, 0, 0, 0)')
  expect(audit.cardBorderBottom, `${label}: seamless transparent bottom seam`).toBe('rgba(0, 0, 0, 0)')
  expect(audit.cardBackdrop, `${label}: no backdrop-filter on opaque status card`).toBe('none')
  expect(audit.backingBackdrop, `${label}: no backdrop-filter on opaque composer backing`).toBe('none')
  expect(audit.cardTransition, `${label}: no background-color transition lag`).toBe('none')
  expect(audit.drawerTransform, `${label}: no idle transform layer on open status drawer`).toBe('none')

  return audit
}

async function assertPaintedFillMatchesComposer(page: Page, audit: StatusCardAudit, label: string) {
  const cardRgb = await meanRgbOfClip(page, audit.cardClip)
  const backingRgb = await meanRgbOfClip(page, audit.backingClip)

  for (let channel = 0; channel < 3; channel += 1) {
    expect(
      Math.abs(cardRgb[channel]! - backingRgb[channel]!),
      `${label}: painted RGB channel ${channel} (${cardRgb.join(',')} vs ${backingRgb.join(',')})`
    ).toBeLessThan(3)
  }
}

async function startGoalInChat(page: Page) {
  const input = composer(page)
  await input.click()
  await input.fill('/goal Keep the docked status pill solid')
  await input.press('Escape')
  await input.press('Enter')
  await expect(page.locator('[data-slot="composer-status-stack"]')).toBeVisible({ timeout: 30_000 })
}

async function switchColorMode(page: Page, mode: 'Dark' | 'Light') {
  const chatHash = await page.evaluate(() => window.location.hash || '#/')
  await page.evaluate(() => {
    window.location.hash = '#/settings?tab=config:appearance'
  })

  const group = page.getByRole('group', { name: 'Color mode', exact: true })
  await expect(group).toBeVisible({ timeout: 30_000 })
  await group.getByText(mode, { exact: true }).click()
  await expect
    .poll(() => page.evaluate(() => window.document.documentElement.classList.contains('dark')))
    .toBe(mode === 'Dark')

  await page.evaluate(hash => {
    window.location.hash = hash
  }, chatHash)
  await expect(composer(page)).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('[data-slot="composer-status-stack"]')).toBeVisible({ timeout: 30_000 })
}

async function switchSkinViaCommand(page: Page, skin: string) {
  const command = `/skin ${skin}`
  const input = composer(page)
  const completionDrawer = page.locator('[data-slot="composer-completion-drawer"]')
  const completionRow = completionDrawer.getByRole('button').filter({ hasText: command }).first()

  await input.click()
  await input.fill(command)
  // `/skin` option completions mount asynchronously (rAF input flush + setTimeout(0));
  // wait for the matching row before pressing Escape so Escape actually closes the
  // drawer instead of letting a late-opening drawer consume Enter as a theme chip.
  await expect(completionRow).toBeVisible({ timeout: 10_000 })
  await input.press('Escape')
  await expect(completionDrawer).toBeHidden({ timeout: 10_000 })
  await input.press('Enter')
  await expect
    .poll(() => page.evaluate(() => window.document.documentElement.hasAttribute('data-custom-skin')))
    .toBe(skin.toLowerCase() !== 'portal')
}

test('Portal composer status stack keeps a solid fill matching the composer across themes, states, and layouts', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-composer-status-bg', async (sandbox, provider, browser) => {
    const longReply = Array.from(
      { length: 28 },
      (_, index) => `Paragraph ${index + 1}: Transcript content scrolling behind the docked composer status stack.`
    ).join('\n\n')
    const streamGate = gate()
    provider.script('U1-seed', [{ text: [longReply] }])
    provider.script('U2-stream', [
      {
        holdAfterFirstChunk: streamGate,
        text: ['Streaming ', 'follow-up ', 'turn ', 'while ', 'status ', 'row ', 'stays ', 'solid.']
      }
    ])

    seedUiPreferences(
      sandbox.hermesHome,
      {
        ...DISCOVERY_SPLASHES_SEEN,
        'hermes-desktop-mode-v1': 'dark',
        'hermes-desktop-theme-v2': 'portal'
      },
      { overwrite: true }
    )

    const context = await browser.newContext({
      colorScheme: 'dark',
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 840 }
    })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    // 1. Seed a scrollable conversation and mount a real /goal status row.
    await send(page, 'U1-seed')
    await expect(page.locator('[data-slot="aui_assistant-message-root"]').first()).toContainText('Paragraph 28', {
      timeout: 30_000
    })
    await startGoalInChat(page)

    // 2. Portal Dark (default + Wing artwork): computed fill, focused/blurred borders, and pixels match the composer card.
    await composer(page).click()
    const focusedDarkAudit = await assertPortalStatusCardMatchesComposer(page, 'Portal Dark (focused)')
    await composer(page).evaluate(element => {
      if (element instanceof HTMLElement) {
        element.blur()
      }
    })
    const darkAudit = await assertPortalStatusCardMatchesComposer(page, 'Portal Dark (blurred)')
    expect(focusedDarkAudit.cardBorderTop, 'Portal Dark: focus strengthens both frames together').not.toBe(
      darkAudit.cardBorderTop
    )
    await assertPaintedFillMatchesComposer(page, darkAudit, 'Portal Dark (blurred)')

    await page.evaluate(() => {
      window.document.documentElement.dataset.artworkDark = 'wing'
    })
    const wingAudit = await assertPortalStatusCardMatchesComposer(page, 'Portal Dark (wing)')
    await assertPaintedFillMatchesComposer(page, wingAudit, 'Portal Dark (wing)')

    // 3. Scrolled up, hovered, blurred, expanded, collapsed, compact, wide, and live second turn.
    const viewport = page.locator('[data-slot="aui_thread-viewport"]').first()
    await expect
      .poll(() => viewport.evaluate(element => element.scrollHeight - element.clientHeight))
      .toBeGreaterThan(200)
    const viewportBox = await viewport.boundingBox()
    await page.mouse.move(viewportBox!.x + viewportBox!.width / 2, viewportBox!.y + viewportBox!.height / 2)
    await expect
      .poll(async () => {
        await page.mouse.wheel(0, -600)

        return page.locator('[data-slot="composer-dock"]').getAttribute('data-thread-scrolled-up')
      })
      .toBe('')
    await page.mouse.move(40, 40)
    await assertPortalStatusCardMatchesComposer(page, 'Portal Dark (scrolled up, unhovered)')

    const dockBox = await page.locator('[data-slot="composer-dock"]').boundingBox()
    await page.mouse.move(dockBox!.x + dockBox!.width / 2, dockBox!.y + dockBox!.height / 2)
    await assertPortalStatusCardMatchesComposer(page, 'Portal Dark (scrolled up, hovered)')

    const goalTrigger = page.locator('[data-slot="composer-status-stack"] .status-section-trigger').first()
    await goalTrigger.click()
    await expect(goalTrigger).toHaveAttribute('aria-expanded', 'true')
    await assertPortalStatusCardMatchesComposer(page, 'Portal Dark (goal expanded)')
    await goalTrigger.click()
    await expect(goalTrigger).toHaveAttribute('aria-expanded', 'false')

    await page.setViewportSize({ width: 390, height: 844 })
    const compactDrawer = page.locator('.status-drawer').first()
    if ((await compactDrawer.getAttribute('data-collapsed')) !== null) {
      await page.locator('[data-slot="status-drawer-toggle"]').first().click()
      await expect(compactDrawer).not.toHaveAttribute('data-collapsed', /.*/)
    }
    await expect(page.locator('[data-slot="composer-status-stack"]')).toBeVisible()
    await assertPortalStatusCardMatchesComposer(page, 'Portal Dark (compact 390px)')

    await page.setViewportSize({ width: 1280, height: 840 })
    try {
      await send(page, 'U2-stream')
      await provider.streamStarted('U2-stream')
      await expect(page.locator('[data-slot="aui_assistant-message-root"]').last()).toContainText('Streaming', {
        timeout: 30_000
      })
      const liveAudit = await assertPortalStatusCardMatchesComposer(page, 'Portal Dark (mid-stream)')
      await assertPaintedFillMatchesComposer(page, liveAudit, 'Portal Dark (mid-stream)')
    } finally {
      streamGate.open()
    }
    await expect(page.locator('[data-slot="aui_assistant-message-root"]').last()).toContainText('stays solid.', {
      timeout: 30_000
    })
    await assertPortalStatusCardMatchesComposer(page, 'Portal Dark (after streaming turn)')

    // 4. Portal Light: fill and hairline frame match the white Portal Light composer card.
    await switchColorMode(page, 'Light')
    const lightAudit = await assertPortalStatusCardMatchesComposer(page, 'Portal Light')
    await assertPaintedFillMatchesComposer(page, lightAudit, 'Portal Light')

    // 5. Portal Custom Skin (Noir): fill matches the custom skin's elevated composer fill.
    await switchColorMode(page, 'Dark')
    await switchSkinViaCommand(page, 'noir')
    const noirAudit = await assertPortalStatusCardMatchesComposer(page, 'Portal Custom Skin (Noir)')
    await assertPaintedFillMatchesComposer(page, noirAudit, 'Portal Custom Skin (Noir)')

    // 6. Classic shell remains unaffected (retains Classic backdrop-filter blur and non-transparent fill).
    const classicUrl = new URL(page.url())
    classicUrl.searchParams.set('shell', 'classic')
    await page.goto(classicUrl.toString())
    await expect(composer(page)).toBeVisible({ timeout: 60_000 })
    await expect(page.locator('html')).not.toHaveAttribute('data-shell', /.*/)
    await expect(page.locator('[data-slot="composer-status-stack"]')).toBeVisible({ timeout: 30_000 })

    const classicAudit = await readStatusCardAudit(page)
    expect(classicAudit).not.toBeNull()
    expect(classicAudit!.cardBg).not.toBe('rgba(0, 0, 0, 0)')
    expect(classicAudit!.cardBackdrop).toContain('blur(')
    expect(classicAudit!.drawerTransform).toBe('matrix(1, 0, 0, 1, 0, 0)')
  })
})
