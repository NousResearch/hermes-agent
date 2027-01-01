import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

async function inspectEnterAnimations(page: Page) {
  return page.evaluate(() => {
    const content = document.querySelector<HTMLElement>('[data-slot="sheet-content"], [data-slot="connection-sheet"]')
    const overlay = document.querySelector<HTMLElement>('[data-slot="sheet-overlay"]')
    const scroll = content?.querySelector<HTMLElement>('[data-sheet-scroll]') ?? null
    const svg = content?.querySelector<SVGSVGElement>('[data-slot="sheet-close-icon"]') ?? null

    const mapAnims = (el: Element | null) =>
      (el?.getAnimations() ?? []).map(anim => {
        const t = anim.effect?.getTiming()

        return {
          delay: typeof t?.delay === 'number' ? t.delay : 0,
          duration: typeof t?.duration === 'number' ? t.duration : 0,
          easing: t?.easing ?? '',
          playState: anim.playState
        }
      })

    return {
      contentAnims: mapAnims(content),
      overlayAnims: mapAnims(overlay),
      stroke0Anims: mapAnims(svg?.querySelector('[data-sheet-close-stroke="0"]') ?? null),
      stroke1Anims: mapAnims(svg?.querySelector('[data-sheet-close-stroke="1"]') ?? null),
      svgAnims: mapAnims(svg),
      wipeAnims: mapAnims(scroll)
    }
  })
}

async function inspectEnterState(page: Page) {
  return page.evaluate(() => {
    const content = document.querySelector<HTMLElement>('[data-slot="sheet-content"], [data-slot="connection-sheet"]')
    const scroll = content?.querySelector<HTMLElement>('[data-sheet-scroll]') ?? null
    const footer = content?.querySelector<HTMLElement>('[data-slot="sheet-footer"], [data-sheet-footer]') ?? null
    const closeBtn = content?.querySelector<HTMLElement>('[data-slot="sheet-close-button"]') ?? null
    const closeCs = closeBtn ? getComputedStyle(closeBtn) : null
    const scrollCs = scroll ? getComputedStyle(scroll) : null
    const contentCs = content ? getComputedStyle(content) : null
    const revealLines = [...(content?.querySelectorAll<HTMLElement>('[style*="--sheet-reveal-delay"]') ?? [])]
      .filter(el => el !== footer)
      .map(el => ({
        delay: Number.parseFloat(el.style.getPropertyValue('--sheet-reveal-delay')),
        index: Number.parseInt(el.style.getPropertyValue('--sheet-reveal-index'), 10),
        tag: el.tagName.toLowerCase()
      }))

    return {
      closeHoverTransition: closeCs?.transitionProperty ?? '',
      closeTransform: closeCs?.transform ?? '',
      contentOpacity: contentCs ? Number.parseFloat(contentCs.opacity) : Number.NaN,
      contentTx: contentCs && contentCs.transform !== 'none' ? new DOMMatrix(contentCs.transform).m41 : 0,
      contentWidth: content?.offsetWidth ?? 0,
      focusInsideSheet: Boolean(content && document.activeElement && content.contains(document.activeElement)),
      footerDelay: footer ? Number.parseFloat(footer.style.getPropertyValue('--sheet-reveal-delay')) : null,
      hasCodiconInClose: Boolean(closeBtn?.querySelector('.codicon')),
      revealLines,
      scrollMask: scrollCs?.maskImage || scrollCs?.webkitMaskImage || '',
      scrollWiping: scroll?.dataset.sheetWiping ?? null
    }
  })
}

async function inspectEnterMotion(page: Page) {
  const [anims, state] = await Promise.all([inspectEnterAnimations(page), inspectEnterState(page)])

  return { ...anims, ...state }
}

async function inspectExitMotion(page: Page) {
  return page.evaluate(() => {
    const content = document.querySelector<HTMLElement>('[data-slot="sheet-content"], [data-slot="connection-sheet"]')
    const overlay = document.querySelector<HTMLElement>('[data-slot="sheet-overlay"]')
    const svg = content?.querySelector<SVGSVGElement>('[data-slot="sheet-close-icon"]') ?? null
    const stroke0 = svg?.querySelector<SVGLineElement>('[data-sheet-close-stroke="0"]') ?? null
    const stroke1 = svg?.querySelector<SVGLineElement>('[data-sheet-close-stroke="1"]') ?? null

    const mapAnims = (el: Element | null) =>
      (el?.getAnimations() ?? []).map(anim => {
        const t = anim.effect?.getTiming()

        return {
          delay: typeof t?.delay === 'number' ? t.delay : 0,
          duration: typeof t?.duration === 'number' ? t.duration : 0,
          easing: t?.easing ?? '',
          playState: anim.playState
        }
      })

    return {
      contentAnims: mapAnims(content),
      focusInside: Boolean(content?.contains(document.activeElement)),
      inert: content?.inert ?? null,
      mounted: Boolean(content),
      overlayAnims: mapAnims(overlay),
      stroke0Anims: mapAnims(stroke0),
      stroke1Anims: mapAnims(stroke1),
      svgAnims: mapAnims(svg)
    }
  })
}

async function waitSheetSettled(page: Page) {
  await page.waitForFunction(() => {
    const content = document.querySelector<HTMLElement>('[data-slot="sheet-content"], [data-slot="connection-sheet"]')

    if (!content) {
      return false
    }

    const scroll = content.querySelector<HTMLElement>('[data-sheet-scroll]')
    const running = content.getAnimations({ subtree: true }).some(anim => anim.playState === 'running')

    return !running && !scroll?.dataset.sheetWiping
  })
}

async function waitSheetClosed(page: Page) {
  await expect(page.locator('[data-slot="sheet-content"], [data-slot="connection-sheet"]')).toHaveCount(0, {
    timeout: 5_000
  })
}

async function assertSheetEnterAndCloseFlows(
  page: Page,
  openTrigger: () => Promise<void>,
  opts: { expectFooter: boolean; label: string; minLines: number }
) {
  // 1. Open and assert enter animations, line-by-line stagger, fade sweep, and drawn ×.
  await openTrigger()
  await page.locator('[data-slot="sheet-content"], [data-slot="connection-sheet"]').waitFor({ state: 'attached' })
  const enter = await inspectEnterMotion(page)

  expect(enter.contentAnims, `${opts.label}: sheet enter animation`).toEqual(
    expect.arrayContaining([expect.objectContaining({ duration: 420, easing: 'cubic-bezier(0.32, 0.72, 0, 1)' })])
  )
  expect(enter.overlayAnims, `${opts.label}: scrim enter animation`).toEqual(
    expect.arrayContaining([expect.objectContaining({ duration: 294, easing: 'ease-out' })])
  )
  expect(enter.contentTx, `${opts.label}: sheet starts off to the right`).toBeGreaterThan(0)
  expect(enter.contentOpacity, `${opts.label}: sheet fades in from < 1`).toBeLessThan(1)
  expect(enter.focusInsideSheet, `${opts.label}: focus moves into sheet immediately`).toBe(true)

  expect(enter.revealLines.length, `${opts.label}: reveal line count`).toBeGreaterThanOrEqual(opts.minLines)
  expect(enter.revealLines[0]?.delay, `${opts.label}: first line starts at 90ms`).toBe(90)

  for (let i = 1; i < enter.revealLines.length - 1; i += 1) {
    const prevGap = enter.revealLines[i]!.delay - enter.revealLines[i - 1]!.delay
    const nextGap = enter.revealLines[i + 1]!.delay - enter.revealLines[i]!.delay

    expect(nextGap, `${opts.label}: gaps shrink toward bottom (${i})`).toBeLessThan(prevGap)
  }

  if (opts.expectFooter) {
    const lastDelay = enter.revealLines[enter.revealLines.length - 1]!.delay
    expect(enter.footerDelay, `${opts.label}: footer arrives with last field`).toBeCloseTo(lastDelay, 3)
  }

  expect(enter.scrollWiping, `${opts.label}: wipe attribute active during enter`).toBe('true')
  expect(enter.scrollMask, `${opts.label}: feathered gradient mask applied during enter`).toContain('linear-gradient')
  expect(enter.wipeAnims, `${opts.label}: wipe sweep animation`).toEqual(
    expect.arrayContaining([
      expect.objectContaining({ delay: 60, duration: 800, easing: 'cubic-bezier(0.2, 0.6, 0.35, 1)' })
    ])
  )

  expect(enter.hasCodiconInClose, `${opts.label}: close × is inline SVG, not codicon`).toBe(false)
  expect(enter.closeTransform, `${opts.label}: close × never rotates`).toBe('none')
  expect(enter.closeHoverTransition, `${opts.label}: close × hover transitions bg+color only`).not.toContain(
    'transform'
  )
  expect(enter.svgAnims, `${opts.label}: × icon fades in at 189ms`).toEqual(
    expect.arrayContaining([expect.objectContaining({ delay: 189, duration: 220, easing: 'ease-out' })])
  )
  expect(enter.stroke0Anims, `${opts.label}: first × stroke draws at 189ms`).toEqual(
    expect.arrayContaining([expect.objectContaining({ delay: 189, duration: 220, easing: 'ease-out' })])
  )
  expect(enter.stroke1Anims, `${opts.label}: second × stroke draws at 249ms`).toEqual(
    expect.arrayContaining([expect.objectContaining({ delay: 249, duration: 220, easing: 'ease-out' })])
  )

  // Wait for enter to finish and verify mask is removed so scrolled content is never clipped.
  await waitSheetSettled(page)
  const settled = await page.evaluate(() => {
    const scroll = document.querySelector<HTMLElement>('[data-sheet-scroll]')
    const cs = scroll ? getComputedStyle(scroll) : null

    return {
      mask: cs ? cs.maskImage || cs.webkitMaskImage : '',
      wiping: scroll?.dataset.sheetWiping ?? null
    }
  })

  expect(settled.wiping, `${opts.label}: wipe attribute cleared after enter`).toBeNull()
  expect(settled.mask, `${opts.label}: mask removed after enter`).toBe('none')

  // Hover close × and verify zero rotation/scale.
  const closeButton = page.locator('[data-slot="sheet-close-button"]').first()
  await closeButton.hover()
  await page.waitForTimeout(180)
  const hoverTransform = await closeButton.evaluate(el => getComputedStyle(el).transform)
  expect(hoverTransform, `${opts.label}: × does not rotate or scale on hover`).toBe('none')

  // 2. Close via × → erases × and leads sheet exit by 70ms.
  await closeButton.click()
  const closeByX = await inspectExitMotion(page)
  expect(closeByX.mounted, `${opts.label}: stays mounted during × exit`).toBe(true)
  expect(closeByX.focusInside, `${opts.label}: focus leaves the closing sheet`).toBe(false)
  expect(closeByX.inert, `${opts.label}: a closing sheet is inert`).toBe(true)
  expect(closeByX.svgAnims, `${opts.label}: × fades out on × close`).toEqual(
    expect.arrayContaining([expect.objectContaining({ duration: 180, easing: 'ease-in' })])
  )
  expect(closeByX.stroke0Anims, `${opts.label}: × stroke 0 erases at 0ms`).toEqual(
    expect.arrayContaining([expect.objectContaining({ delay: 0, duration: 160, easing: 'ease-in' })])
  )
  expect(closeByX.stroke1Anims, `${opts.label}: × stroke 1 erases at 30ms`).toEqual(
    expect.arrayContaining([expect.objectContaining({ delay: 30, duration: 160, easing: 'ease-in' })])
  )
  expect(closeByX.contentAnims, `${opts.label}: sheet exit leads by 70ms after × click`).toEqual(
    expect.arrayContaining([
      expect.objectContaining({ delay: 70, duration: 220, easing: 'cubic-bezier(0.4, 0, 1, 1)' })
    ])
  )
  expect(closeByX.overlayAnims, `${opts.label}: scrim exit leads by 70ms after × click`).toEqual(
    expect.arrayContaining([expect.objectContaining({ delay: 70, duration: 220, easing: 'ease-in' })])
  )
  await waitSheetClosed(page)

  // 3. Close via Escape → immediate 220ms exit (0ms delay), no × erase.
  await openTrigger()
  await waitSheetSettled(page)
  await page.keyboard.press('Escape')
  const closeByEsc = await inspectExitMotion(page)
  expect(closeByEsc.mounted, `${opts.label}: stays mounted during Esc exit`).toBe(true)
  expect(closeByEsc.focusInside, `${opts.label}: Escape leaves no key target inside the closing sheet`).toBe(false)
  expect(closeByEsc.inert, `${opts.label}: a sheet closed with Escape is inert`).toBe(true)
  expect(closeByEsc.svgAnims, `${opts.label}: no × erase on Esc`).toHaveLength(0)
  expect(closeByEsc.contentAnims, `${opts.label}: immediate 220ms exit on Esc`).toEqual(
    expect.arrayContaining([expect.objectContaining({ delay: 0, duration: 220, easing: 'cubic-bezier(0.4, 0, 1, 1)' })])
  )
  await waitSheetClosed(page)

  // 4. Close via scrim click → immediate 220ms exit (0ms delay), no × erase.
  await openTrigger()
  await waitSheetSettled(page)
  await page.mouse.click(24, 240)
  const closeByScrim = await inspectExitMotion(page)
  expect(closeByScrim.mounted, `${opts.label}: stays mounted during scrim exit`).toBe(true)
  expect(closeByScrim.svgAnims, `${opts.label}: no × erase on scrim click`).toHaveLength(0)
  expect(closeByScrim.contentAnims, `${opts.label}: immediate 220ms exit on scrim`).toEqual(
    expect.arrayContaining([expect.objectContaining({ delay: 0, duration: 220, easing: 'cubic-bezier(0.4, 0, 1, 1)' })])
  )
  await waitSheetClosed(page)

  // 5. Mid-open interruption reverses smoothly from current position (never jumps to 0).
  await openTrigger()
  await page.locator('[data-slot="sheet-content"], [data-slot="connection-sheet"]').waitFor({ state: 'attached' })
  await page.waitForTimeout(75)

  const midCheck = await page.evaluate(async () => {
    const content = document.querySelector<HTMLElement>('[data-slot="sheet-content"], [data-slot="connection-sheet"]')

    if (!content) {
      return null
    }

    const readTx = () => {
      const t = getComputedStyle(content).transform

      return t && t !== 'none' ? new DOMMatrix(t).m41 : 0
    }

    // The last line the reveal staggers in is still hidden this early in the enter.
    const lines = content.querySelectorAll<HTMLElement>('[style*="--sheet-reveal-delay"]')
    const lastLine = lines.item(lines.length - 1)
    const lineOpacity = () => Number.parseFloat(getComputedStyle(lastLine).opacity)

    const txBefore = readTx()
    const lineBefore = lineOpacity()
    content.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Escape' }))

    // Wait one frame for React's layout effect to swap to the exit animation and pause the reveal.
    await new Promise(resolve => requestAnimationFrame(resolve))
    const txRightAfter = readTx()
    const lineAfter = lineOpacity()
    const lastLinePaused = lastLine.getAnimations().some(animation => animation.playState === 'paused')
    const exitKeyframes = content
      .getAnimations()
      .map(a => (a.effect instanceof KeyframeEffect ? a.effect.getKeyframes() : []))
    const wiping = content.querySelector<HTMLElement>('[data-sheet-scroll]')?.dataset.sheetWiping ?? null

    // Wait two more frames to prove the held reveal stays frozen while the sheet leaves.
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
    const lineWhileExiting = lineOpacity()

    return {
      exitKeyframes,
      lastLinePaused,
      lineAfter,
      lineBefore,
      lineWhileExiting,
      txBefore,
      txRightAfter,
      width: content.offsetWidth,
      wiping
    }
  })

  expect(midCheck, `${opts.label}: mid-enter snapshot`).not.toBeNull()
  expect(midCheck!.txBefore, `${opts.label}: interrupted while still travelling in`).toBeGreaterThan(20)
  expect(
    midCheck!.txRightAfter,
    `${opts.label}: reversed from mid-enter without jumping to 0 (before=${midCheck!.txBefore}, after=${midCheck!.txRightAfter})`
  ).toBeGreaterThanOrEqual(midCheck!.txBefore - 25)
  expect(midCheck!.lastLinePaused, `${opts.label}: interrupted reveal pauses instead of canceling`).toBe(true)
  expect(
    midCheck!.lineAfter,
    `${opts.label}: a line still revealing stays partial instead of snapping fully shown (before=${midCheck!.lineBefore}, after=${midCheck!.lineAfter})`
  ).toBeLessThan(0.85)
  expect(
    Math.abs(midCheck!.lineWhileExiting - midCheck!.lineAfter),
    `${opts.label}: paused reveal stays frozen while exiting (after=${midCheck!.lineAfter}, later=${midCheck!.lineWhileExiting})`
  ).toBeLessThanOrEqual(0.01)
  expect(midCheck!.lineBefore, `${opts.label}: interrupted while the last line was still hidden`).toBeLessThan(0.5)
  expect(midCheck!.wiping, `${opts.label}: the fade sweep stays on while the sheet leaves`).toBe('true')
  await waitSheetClosed(page)
}

async function assertSingleFocusRingOnCloseButton(page: Page) {
  for (let i = 0; i < 20; i += 1) {
    await page.keyboard.press('Shift+Tab')
    const focusedClose = await page.evaluate(
      () => document.activeElement?.matches('[data-slot="sheet-close-button"]') ?? false
    )

    if (focusedClose) {
      break
    }
  }

  const focusStyle = await page.evaluate(() => {
    const closeBtn = document.querySelector<HTMLElement>('[data-slot="sheet-close-button"]')
    const cs = closeBtn ? getComputedStyle(closeBtn) : null

    return {
      boxShadow: cs?.boxShadow ?? null,
      focusVisible: closeBtn?.matches(':focus-visible') ?? false,
      outlineStyle: cs?.outlineStyle ?? null
    }
  })

  expect(focusStyle.focusVisible, 'close × button receives keyboard :focus-visible').toBe(true)
  expect(focusStyle.outlineStyle, 'close × button renders the Portal focus outline').toBe('solid')
  expect(focusStyle.boxShadow, 'close × button retires Tailwind focus-visible ring box-shadow').toBe('none')
}

async function openFirstRoutineDetail(page: Page) {
  await page.evaluate(() => {
    window.location.hash = '#/cron'
  })

  const editButton = page.getByRole('button', { exact: true, name: 'Edit routine' })
  const firstRoutineRow = page.locator('.routines-row').first()

  await expect(editButton.or(firstRoutineRow)).toBeVisible({ timeout: 20_000 })

  if (await firstRoutineRow.isVisible()) {
    await firstRoutineRow.click()
  }

  await expect(editButton).toBeVisible({ timeout: 20_000 })

  return editButton
}

test('HADESK-408: Routine and Connections sheets slide+fade, reveal line by line, sweep, draw/erase ×, interrupt smoothly, and respect reduced motion', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-sheet-motion', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, { 'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE) })

    const cronDir = join(sandbox.hermesHome, 'cron')
    mkdirSync(cronDir, { recursive: true })
    writeFileSync(
      join(cronDir, 'jobs.json'),
      JSON.stringify(
        {
          jobs: [
            {
              created_at: '2026-12-01T08:00:00Z',
              deliver: 'local',
              enabled: true,
              id: 'routine-weekly-review',
              name: 'Weekly review',
              next_run_at: '2026-12-11T16:00:00Z',
              prompt: 'Every Friday, summarize what shipped this week and what is still open.',
              schedule: { expr: '0 16 * * 5', kind: 'cron' },
              schedule_display: 'Every Friday at 4:00 PM',
              state: 'active'
            }
          ]
        },
        null,
        2
      )
    )

    const context = await browser.newContext({ colorScheme: 'dark', viewport: { height: 900, width: 1440 } })
    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()
    page.setDefaultTimeout(20_000)

    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    // Routine sheet (#/cron) — enter detail view, then open Edit sheet.
    const editButton = await openFirstRoutineDetail(page)

    await assertSheetEnterAndCloseFlows(page, () => editButton.click(), {
      expectFooter: true,
      label: 'RoutineSheet',
      minLines: 9
    })
    await expect(editButton, 'RoutineSheet restores focus to Edit trigger on close').toBeFocused()

    // Settled sheet must not retain a transform containing block that shifts nested Radix poppers.
    await editButton.click()
    await waitSheetSettled(page)
    const settledState = await page.evaluate(() => {
      const content = document.querySelector<HTMLElement>('[data-slot="sheet-content"]')

      return {
        transform: content ? getComputedStyle(content).transform : null
      }
    })
    expect(settledState.transform, 'settled RoutineSheet leaves no residual transform').toBe('none')
    await assertSingleFocusRingOnCloseButton(page)

    const freqTrigger = page.locator('#routine-frequency button[role="combobox"]').first()
    await freqTrigger.click()
    const listbox = page.getByRole('listbox')
    await expect(listbox).toBeVisible()
    const [triggerBox, listBox] = await Promise.all([freqTrigger.boundingBox(), listbox.boundingBox()])
    expect(triggerBox && listBox, 'nested SelectContent renders inside viewport').toBeTruthy()
    expect(Math.abs(listBox!.x - triggerBox!.x), 'SelectContent aligns horizontally with its trigger').toBeLessThan(40)
    await page.keyboard.press('Escape')
    await page.keyboard.press('Escape')
    await waitSheetClosed(page)

    // Connections sheet (#/connections?tab=connectors) — target a connector row rather than a
    // Model providers row (ProviderSheet has 2 reveal lines; ConnectionSheet has 3+ staggered lines).
    await page.evaluate(() => {
      window.location.hash = '#/connections?tab=connectors'
    })
    const firstConnectionRow = page
      .locator('.conn-section')
      .filter({ hasNotText: 'Model providers' })
      .locator('.conn-app-row')
      .first()
    await expect(firstConnectionRow).toBeVisible({ timeout: 20_000 })

    await assertSheetEnterAndCloseFlows(page, () => firstConnectionRow.click(), {
      expectFooter: false,
      label: 'ConnectionSheet',
      minLines: 3
    })

    // Reduced motion: instant open and close on both sheets with zero WAAPI animations and no wipe mask.
    await page.emulateMedia({ reducedMotion: 'reduce' })
    await firstConnectionRow.click()
    await expect(page.locator('[data-slot="connection-sheet"]')).toBeVisible()
    const rmConn = await page.evaluate(() => {
      const content = document.querySelector<HTMLElement>('[data-slot="connection-sheet"]')
      const scroll = content?.querySelector<HTMLElement>('[data-sheet-scroll]') ?? null
      const cs = content ? getComputedStyle(content) : null

      return {
        anims: content ? content.getAnimations({ subtree: true }).length : -1,
        opacity: cs ? Number.parseFloat(cs.opacity) : Number.NaN,
        transform: cs?.transform ?? '',
        wiping: scroll?.dataset.sheetWiping ?? null
      }
    })
    expect(rmConn.anims, 'reduced motion ConnectionSheet: zero WAAPI animations').toBe(0)
    expect(rmConn.wiping, 'reduced motion ConnectionSheet: no wipe mask').toBeNull()
    expect(rmConn.opacity, 'reduced motion ConnectionSheet: immediate full opacity').toBe(1)
    expect(rmConn.transform, 'reduced motion ConnectionSheet: immediate resting position').toBe('none')
    await page.locator('[data-slot="sheet-close-button"]').first().click()
    await expect(page.locator('[data-slot="connection-sheet"]')).toHaveCount(0, { timeout: 500 })

    const rmEditButton = await openFirstRoutineDetail(page)
    await rmEditButton.click()
    await expect(page.locator('[data-slot="sheet-content"]')).toBeVisible()

    const rmOpen = await page.evaluate(() => {
      const content = document.querySelector<HTMLElement>('[data-slot="sheet-content"]')
      const scroll = content?.querySelector<HTMLElement>('[data-sheet-scroll]') ?? null
      const cs = content ? getComputedStyle(content) : null

      return {
        anims: content ? content.getAnimations({ subtree: true }).length : -1,
        opacity: cs ? Number.parseFloat(cs.opacity) : Number.NaN,
        transform: cs?.transform ?? '',
        wiping: scroll?.dataset.sheetWiping ?? null
      }
    })

    expect(rmOpen.anims, 'reduced motion: zero WAAPI animations on open').toBe(0)
    expect(rmOpen.wiping, 'reduced motion: no wipe mask').toBeNull()
    expect(rmOpen.opacity, 'reduced motion: immediate full opacity').toBe(1)
    expect(rmOpen.transform, 'reduced motion: immediate resting position').toBe('none')

    await page.locator('[data-slot="sheet-close-button"]').first().click()
    await expect(page.locator('[data-slot="sheet-content"]')).toHaveCount(0, { timeout: 500 })

    await context.close()
  })
})
